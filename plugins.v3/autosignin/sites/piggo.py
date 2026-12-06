import hashlib
import hmac
import re
import secrets
import time
from typing import Any, Optional, Tuple
from urllib.parse import urlparse

from ruamel.yaml import CommentedMap

from app.sdk.config import settings
from app.sdk.logging import logger
from app.plugins.autosignin.sites import _ISiteSigninHandler, match_site_domain
from app.sdk.network import RequestUtils


class Piggo(_ISiteSigninHandler):
    """
    猪猪网页端签到：前端 `/v1/web/*` 接口用浏览器登录态 JWT（站点 Token）做 Bearer 认证，
    并对除 boot / auth/sign 之外的请求附加 HMAC-SHA256 签名（X-Spa-Hmac），签名密钥由
    `auth/sign` 下发。实验室 API（宿主搜索 / 连测用的 API Key）没有签到接口。
    """

    # 匹配的站点Url，每一个实现类都需要设置为自己的站点Url
    site_url = "piggo.me"
    # 签到接口本身完成登录保号，失败后不再重复调用做登录回退。
    signin_is_login = True
    # 仅配置 API Key 时交由宿主实验室接口确认登录；配置 Token 时才执行网页签到。
    signin_session_field = "token"

    _web_api = "https://{host}/v1/web"
    _web_path = "/v1/web"
    # 前端固定请求头，参与指纹但不参与签名校验；站点发版可能变化。
    _client_version = "1.0.0"
    _web_version = "1"
    # 签到接口 HTTP 422 且 data.need_captcha 为真：首次签到需要 Cloudflare Turnstile，token 由 WebSocket 推送的
    # sitekey 换取，本插件不接入；当天已签到不受影响。
    _need_captcha_code = 422
    # 业务码 0 成功。
    _code_ok = 0
    # 站点限流：HTTP 429。
    _rate_limited = 429

    @classmethod
    def match(cls, url: str) -> bool:
        """
        按域名匹配猪猪，兼容 www 与子域。
        :param url: 站点Url
        :return: 是否匹配，如匹配则会调用该类的signin方法
        """
        return match_site_domain(url, cls.site_url)

    def signin(self, site_info: CommentedMap) -> Tuple[bool, str]:
        """
        执行签到操作
        :param site_info: 站点信息，含有站点Url、站点Token（浏览器登录态 JWT）等信息
        :return: 签到结果信息
        """
        token = str(site_info.get("token") or "").strip()
        if token.lower().startswith("bearer "):
            token = token[7:].strip()
        if not token:
            return False, "签到失败，未配置站点Token（需填写浏览器登录态 Bearer Token，API Key 不能用于签到）"
        host = self._host(site_info.get("url")) or self.site_url
        api = self._web_api.format(host=host)

        # 1. 换签名密钥：auth/sign 免签名，401 即 Token 失效。
        sign_key, message = self._sign_key(api, token, site_info)
        if not sign_key:
            return False, message

        # 2. 先查当日状态：已签到直接确认，不触发签到接口的人机验证。日期以站点返回的 today 为准，避免宿主时区偏差。
        calendar, message = self._calendar(api, token, sign_key, site_info)
        if calendar is None:
            return False, message
        today = str(calendar.get("today") or "").strip()
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", today):
            return False, "签到失败，签到状态接口未返回站点日期"
        attendance = self._attendance(calendar)
        if attendance.get("status") == "checked":
            return True, f"签到成功，今日已签到，连续 {self._int(attendance.get('streak'))} 天"

        # 3. 提交签到，响应体是整月的日历，以当日 attendance.status 为准。
        result, message = self._attendance_request(api, token, sign_key, site_info, today)
        if result is None:
            return False, message
        attendance = self._attendance(result)
        if attendance.get("status") == "checked":
            checkin = result.get("checkin") if isinstance(result.get("checkin"), dict) else {}
            points = self._int(checkin.get("points"))
            return True, (f"签到成功，获得 {points} 魔力，连续 {self._int(attendance.get('streak'))} 天"
                          if points else f"签到成功，连续 {self._int(attendance.get('streak'))} 天")
        return False, "签到失败，签到接口未确认签到结果"

    def login(self, site_info: CommentedMap) -> Tuple[bool, str]:
        """
        执行登录操作
        :param site_info: 站点信息，含有站点Url、站点Token（浏览器登录态 JWT）等信息
        :return: 登录结果信息
        """
        return self.signin(site_info)

    def _sign_key(self, api: str, token: str, site_info: CommentedMap) -> Tuple[str, str]:
        """读取 auth/sign 下发的签名密钥；Token 失效、限流与防护分别给出明确原因。"""
        payload, status = self._json(api, "/auth/sign", token, site_info, sign_key="")
        if status == 401:
            return "", "签到失败，Token登录态已失效，请重新登录站点后更新Token"
        if status == 0:
            return "", "签到失败，无法连接站点网页接口"
        if status == self._rate_limited:
            return "", "签到失败，站点限流：HTTP 429，请稍后重试"
        if status != 200 or payload is None:
            return "", f"签到失败，站点签名接口状态码：{status}！"
        if payload.get("code") != self._code_ok:
            return "", self._business_failure(payload, "签到失败，站点签名接口返回异常")
        sign = str(self._data(payload).get("sign") or "").strip().lower()
        if not re.fullmatch(r"[0-9a-f]{64}", sign):
            return "", "签到失败，站点签名接口未返回签名密钥"
        return sign, ""

    def _calendar(self, api: str, token: str, sign_key: str, site_info: CommentedMap) -> Tuple[Optional[dict], str]:
        """读取当月日历（不带 day 参数时详情即今天）；已签到时无需再调签到接口。"""
        payload, status = self._json(api, "/calendar", token, site_info, sign_key=sign_key)
        if status == 401:
            return None, "签到失败，Token登录态已失效，请重新登录站点后更新Token"
        if status == 0:
            return None, "签到失败，无法连接站点网页接口"
        if status == self._rate_limited:
            return None, "签到失败，站点限流：HTTP 429，请稍后重试"
        if status != 200 or payload is None:
            return None, f"签到失败，签到状态接口状态码：{status}！"
        if payload.get("code") != self._code_ok:
            return None, self._business_failure(payload, "签到失败，签到状态接口返回异常")
        calendar = self._data(payload)
        if not isinstance(calendar.get("cells"), list):
            return None, "签到失败，签到状态接口返回数据异常"
        return calendar, ""

    def _attendance_request(self, api: str, token: str, sign_key: str, site_info: CommentedMap,
                            ymd: str) -> Tuple[Optional[dict], str]:
        """提交当日签到；站点要求人机验证时明确报不支持，不猜测验证码。"""
        payload, status = self._json(api, "/calendar/attendance", token, site_info, sign_key=sign_key,
                                     method="post", json={"ymd": ymd})
        if status == 401:
            return None, "签到失败，Token登录态已失效，请重新登录站点后更新Token"
        if status == 0:
            return None, "签到失败，无法连接站点网页接口"
        if status == self._rate_limited:
            return None, "签到失败，站点限流：HTTP 429，请稍后重试"
        if status == self._need_captcha_code and self._needs_captcha(payload):
            return None, ("签到失败，站点要求人机验证（Turnstile 验证码）：猪猪网页签到的验证码 sitekey 由"
                          "WebSocket 推送，本插件暂不支持，请在网页端手动签到")
        if status != 200 or payload is None:
            return None, f"签到失败，签到接口状态码：{status}！"
        if payload.get("code") != self._code_ok:
            return None, self._business_failure(payload, "签到失败，签到接口返回异常")
        calendar = self._data(payload)
        if not isinstance(calendar.get("cells"), list):
            return None, "签到失败，签到接口返回数据异常"
        return calendar, ""

    def _json(self, api: str, path: str, token: str, site_info: CommentedMap, sign_key: str,
              method: str = "get", params: dict = None, json: dict = None) -> Tuple[Optional[dict], int]:
        """
        发起网页接口请求并解析 JSON。

        :param sign_key: 签名密钥；空串表示该接口免签名（auth/sign）
        :return: (JSON 对象或 None, HTTP 状态码；请求失败为 0)
        """
        ts = str(int(time.time()))
        nonce = secrets.token_hex(16)
        headers = {
            "Accept": "application/json",
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "X-Requested-With": "XMLHttpRequest",
            "ts": ts,
            "version": self._client_version,
            "webversion": self._web_version,
            "visitorid": self._visitor_id(token),
        }
        ua = str(site_info.get("ua") or "").strip()
        if ua:
            # 显式传入 headers 时 RequestUtils 不再补 UA，需要自行带上站点 UA。
            headers["User-Agent"] = ua
        if sign_key:
            # 前端按「baseURL + path」规范化后签名，签名路径必须带 /v1/web 前缀。
            headers["X-Spa-Nonce"] = nonce
            headers["X-Spa-Hmac"] = self._spa_hmac(sign_key, method, f"{self._web_path}{path}", ts, nonce)
        try:
            client = RequestUtils(cookies="", headers=headers,
                                  timeout=site_info.get("timeout") or 20,
                                  proxies=settings.PROXY if site_info.get("proxy") else None)
            if method == "post":
                res = client.post_res(url=f"{api}{path}", json=json or {}, raise_exception=True)
            else:
                res = client.get_res(url=f"{api}{path}", params=params, raise_exception=True)
        except Exception as err:
            logger.error(f"{site_info.get('name')} 网页接口请求异常：{path} {str(err)}")
            return None, 0
        if res is None:
            return None, 0
        try:
            payload = res.json()
        except ValueError:
            payload = None
        return (payload if isinstance(payload, dict) else None), res.status_code

    @staticmethod
    def _spa_hmac(sign_key: str, method: str, path: str, ts: str, nonce: str) -> str:
        """
        按前端算法生成签名：HMAC-SHA256(密钥, "METHOD\\n小写路径\\n秒级时间戳\\n随机串") 的十六进制结果。

        路径不含查询串、协议与主机，前后不带斜杠并转小写；密钥按 ASCII 字节参与计算。
        """
        normalized = re.sub(r"/{2,}", "/", path.split("?", 1)[0]).strip("/").lower()
        message = f"{method.upper()}\n{normalized}\n{ts}\n{nonce}"
        return hmac.new(sign_key.encode(), message.encode(), hashlib.sha256).hexdigest()

    @staticmethod
    def _visitor_id(token: str) -> str:
        """按登录态稳定派生访客指纹，避免每轮签到都被识别为新设备。"""
        return hashlib.sha256(token.encode()).hexdigest()[:32]

    @staticmethod
    def _host(url: str) -> str:
        """提取主机名，站点地址可能缺少协议头。"""
        raw = str(url or "").strip()
        return (urlparse(raw if "//" in raw else f"//{raw}").hostname or "").lower()

    @staticmethod
    def _attendance(calendar: dict) -> dict:
        """取日历详情里的当日签到状态；缺失时返回空字典。"""
        detail = calendar.get("detail")
        attendance = detail.get("attendance") if isinstance(detail, dict) else None
        return attendance if isinstance(attendance, dict) else {}

    @staticmethod
    def _int(value: Any) -> int:
        try:
            return int(value)
        except (TypeError, ValueError):
            return 0

    @staticmethod
    def _data(payload: dict) -> dict:
        """取信封里的 data 对象；缺失或类型异常时返回空字典。"""
        data = payload.get("data")
        return data if isinstance(data, dict) else {}

    @staticmethod
    def _needs_captcha(payload: Optional[dict]) -> bool:
        """站点以 422 + data.need_captcha / site_captcha 要求人机验证。"""
        if not isinstance(payload, dict):
            return False
        data = payload.get("data")
        data = data if isinstance(data, dict) else {}
        return data.get("need_captcha") is True or data.get("site_captcha") is True or payload.get("site_captcha") is True

    @staticmethod
    def _message(payload: dict) -> str:
        data = payload.get("data")
        detail = str((data or {}).get("message") or "").strip() if isinstance(data, dict) else ""
        return detail or str(payload.get("msg") or "").strip()

    @classmethod
    def _business_failure(cls, payload: dict, fallback: str) -> str:
        """未识别的业务码保留站点返回的原因。"""
        message = cls._message(payload)
        return f"签到失败，{message}" if message else fallback
