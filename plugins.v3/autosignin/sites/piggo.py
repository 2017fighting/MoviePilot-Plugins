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
from app.plugins.autosignin.result import SiteResult, proxy_host_of, turnstile_failure_reason
from app.plugins.autosignin.sites import _ISiteSigninHandler, match_site_domain
from app.sdk.network import RequestUtils


class _IdleLocked(Exception):
    """
    站点把当前登录态标记为闲置锁定（HTTP 423 idle_locked）。

    解锁要过 lab-unlock 的 passkey / SRP 二次验证，插件没有也不应持有登录密码；重试和登录回退只会
    重复同一次失败，因此直接归为不可重试的持久失败。
    """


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
    # 签到接口 HTTP 422 且 data.need_captcha 为真：首次签到需要 Cloudflare Turnstile。
    _need_captcha_code = 422
    # 页面闲置锁定时站点把 /v1/web 全部接口改为 423，需要用户手动解锁。
    _idle_locked_code = 423
    # 业务码 0 成功。
    _code_ok = 0
    # 站点限流：HTTP 429。
    _rate_limited = 429
    # 猪猪首次签到要过的 Turnstile sitekey：站点不用 HTML 容器，而是在前端用 turnstile.render 显式渲染，
    # sitekey 只由 WebSocket 事件 captcha.public 推送（HTTP 响应里没有）。这里是抓包里从挑战 iframe
    # 路径反解出的同一枚公开 sitekey；站点换配置时会变，变了的直接表现是解盾报 sitekey 类错误。
    _turnstile_sitekey = "0x4AAAAAAFuYIu9rTvMQfLn5"
    # 签到对话框渲染在 SPA 的日历路由，解盾服务要按这个地址与页面出 token。
    _turnstile_page = "/calendar"
    # 单次解盾上限（秒），与通用 Turnstile 分支的解盾预算同量级。
    _turnstile_solve_limit = 90

    @classmethod
    def match(cls, url: str) -> bool:
        """
        按域名匹配猪猪，兼容 www 与子域。
        :param url: 站点Url
        :return: 是否匹配，如匹配则会调用该类的signin方法
        """
        return match_site_domain(url, cls.site_url)

    def signin(self, site_info: CommentedMap) -> Any:
        """
        执行签到操作。

        :param site_info: 站点信息，含有站点Url、站点Token（浏览器登录态 JWT）等信息
        :return: 签到结果信息；需要带失败码分流时直接返回 SiteResult，其余仍为 (state, message)
        """
        try:
            return self._signin(site_info)
        except _IdleLocked:
            return SiteResult(site_info.get("name"),
                              "签到失败，站点处于闲置锁定，请先手动登录站点解锁", False, False, "idle_locked")

    def _signin(self, site_info: CommentedMap) -> Any:
        """
        执行签到操作：读签名密钥 → 读日历 → 未签到时提交，首次签到的人机验证交给宿主 cfsolve 解。

        :param site_info: 站点信息，含有站点Url、站点Token（浏览器登录态 JWT）等信息
        :return: 签到结果信息；解盾失败时直接返回带错误码的 SiteResult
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
        result, message, need_captcha = self._attendance_request(api, token, sign_key, site_info, today)
        if need_captcha:
            # 首次签到站点要求人机验证：解一枚 Turnstile token 后带 captcha 字段重提一次。
            # 提交那次用解盾身份的 UA 与 cfsolve 出口，否则站点与 Cloudflare 都可能判 token 无效。
            captcha, solver_ua, solver_proxies, failure = self._solve_turnstile(site_info)
            if failure is not None:
                return failure
            result, message, need_captcha = self._attendance_request(
                api, token, sign_key, site_info, today, captcha=captcha,
                ua=solver_ua, proxies=solver_proxies)
            if need_captcha:
                # token 刚解出就提交，再被拒更可能是站点拒绝了这次解盾；与通用分支一致，站点拒绝不重发。
                return False, "签到失败，人机验证未通过"
        if result is None:
            return False, message
        attendance = self._attendance(result)
        if attendance.get("status") == "checked":
            checkin = result.get("checkin") if isinstance(result.get("checkin"), dict) else {}
            points = self._int(checkin.get("points"))
            return True, (f"签到成功，获得 {points} 魔力，连续 {self._int(attendance.get('streak'))} 天"
                          if points else f"签到成功，连续 {self._int(attendance.get('streak'))} 天")
        return False, "签到失败，签到接口未确认签到结果"

    def login(self, site_info: CommentedMap) -> Any:
        """
        执行登录操作
        :param site_info: 站点信息，含有站点Url、站点Token（浏览器登录态 JWT）等信息
        :return: 登录结果信息
        """
        return self.signin(site_info)

    def _solve_turnstile(self, site_info: CommentedMap) -> Tuple[str, str, Any, Optional[SiteResult]]:
        """
        解 Cloudflare Turnstile，拿回可提交的 token。

        身份、出口与 token 校验走宿主 cfsolve（与通用 Turnstile 分支同一套契约）：service 回显的 UA
        必须与本次提交用的 UA 逐字相同，回显的出口必须与本次解析出的代理一致。

        :param site_info: 站点信息
        :return: (token, 解盾身份 UA, 提交用代理, 失败结果)；失败时前两项为空、第四项为 SiteResult
        """
        site = site_info.get("name")
        cloudflare = self._cloudflare()
        if cloudflare is None:
            return "", "", None, SiteResult(
                site, "签到失败，首次签到需要 Turnstile 人机验证，请在宿主配置 cfsolve 后重试",
                False, False, "not_configured")
        query = getattr(cloudflare, "query_identity", None)
        if query is None:
            return "", "", None, SiteResult(
                site, "签到失败，宿主 cfsolve 门面版本过低，无法解 Turnstile 人机验证",
                False, False, "identity_unavailable")
        identity = query()
        user_agent = str(getattr(identity, "user_agent", "") or "") if getattr(identity, "ok", False) else ""
        if not user_agent:
            code = str(getattr(identity, "code", "") or "") or "identity_unavailable"
            return "", "", None, SiteResult(site, f"签到失败，{turnstile_failure_reason(code)}", False, False, code)
        proxy = cloudflare.proxy_url(use_proxy=site_info.get("proxy"), proxies=settings.PROXY)
        page_url = f"https://{self._host(site_info.get('url')) or self.site_url}{self._turnstile_page}"
        # cfsolve 的 page_source=html 分支不会自己导航，直接给它 SPA 壳页面，它按同一地址渲染 widget；
        # 壳页面读不到时退回让服务自己导航。
        shell = self._page_shell(page_url, user_agent, site_info)
        result = cloudflare.solve_turnstile(page_url, html=shell or None, sitekey=self._turnstile_sitekey,
                                            proxy=proxy, timeout=self._turnstile_solve_limit)
        if not getattr(result, "ok", False):
            code = str(getattr(result, "code", "") or "")
            request_id = str(getattr(result, "request_id", "") or "") or "-"
            logger.warn(f"{site} Turnstile 解盾失败：code={code or 'unknown'} request_id={request_id}")
            return "", "", None, SiteResult(site, f"签到失败，{turnstile_failure_reason(code)}", False, False, code)
        if str(getattr(result, "user_agent", "") or "") != user_agent:
            return "", "", None, SiteResult(
                site, f"签到失败，{turnstile_failure_reason('identity_mismatch')}", False, False, "identity_mismatch")
        proxy_host = str(getattr(result, "proxy_host", "") or "").strip()
        if proxy_host and proxy_host != proxy_host_of(proxy):
            logger.warn(f"{site} Turnstile 解盾出口不一致：service={proxy_host} request={proxy_host_of(proxy)} "
                        f"request_id={getattr(result, 'request_id', '') or '-'}")
            return "", "", None, SiteResult(
                site, f"签到失败，{turnstile_failure_reason('proxy_mismatch')}", False, False, "proxy_mismatch")
        token = str(getattr(getattr(result, "turnstile", None), "token", "") or "")
        if not token:
            return "", "", None, SiteResult(
                site, f"签到失败，{turnstile_failure_reason('empty_token')}", False, False, "empty_token")
        proxies = {"http": None, "https": None} if proxy == "direct" else {"http": proxy, "https": proxy}
        return token, user_agent, proxies, None

    @staticmethod
    def _cloudflare() -> Any:
        """惰性获取宿主 cfsolve 门面（app.sdk.cloudflare）；不可用时返回 None。"""
        try:
            from app.sdk import cloudflare
            return cloudflare
        except Exception as e:
            logger.debug(f"宿主未提供 cfsolve 门面，猪猪 Turnstile 签到不可用：{str(e)}")
            return None

    @staticmethod
    def _page_shell(page_url: str, ua: str, site_info: CommentedMap) -> str:
        """读 SPA 壳页面交给解盾服务；读不到或状态码非 200 时返回空串，由服务自己导航。"""
        try:
            res = RequestUtils(headers={"Accept": "text/html", "User-Agent": ua},
                               timeout=site_info.get("timeout") or 20,
                               proxies=settings.PROXY if site_info.get("proxy") else None).get_res(url=page_url)
        except Exception as err:
            logger.debug(f"{site_info.get('name')} SPA 壳页面读取失败：{str(err)}")
            return ""
        if res is None or res.status_code != 200:
            return ""
        return str(res.text or "")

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
                            ymd: str, captcha: str = "", ua: str = "",
                            proxies: Any = None) -> Tuple[Optional[dict], str, bool]:
        """
        提交当日签到。

        :param captcha: Turnstile token；空串表示不带验证码提交
        :param ua: 提交用的 UA；空串用站点配置的 UA（带 token 时必须用解盾身份 UA）
        :param proxies: 提交用的代理；None 用站点配置的代理设置
        :return: (日历, 失败文案, 站点是否要求人机验证)
        """
        body = {"ymd": ymd}
        if captcha:
            body["captcha"] = captcha
        payload, status = self._json(api, "/calendar/attendance", token, site_info, sign_key=sign_key,
                                     method="post", json=body, ua=ua, proxies=proxies)
        if status == 401:
            return None, "签到失败，Token登录态已失效，请重新登录站点后更新Token", False
        if status == 0:
            return None, "签到失败，无法连接站点网页接口", False
        if status == self._rate_limited:
            return None, "签到失败，站点限流：HTTP 429，请稍后重试", False
        if status == self._need_captcha_code and self._needs_captcha(payload):
            return None, "签到失败，人机验证未通过", True
        if status != 200 or payload is None:
            return None, f"签到失败，签到接口状态码：{status}！", False
        if payload.get("code") != self._code_ok:
            return None, self._business_failure(payload, "签到失败，签到接口返回异常"), False
        calendar = self._data(payload)
        if not isinstance(calendar.get("cells"), list):
            return None, "签到失败，签到接口返回数据异常", False
        return calendar, "", False

    def _json(self, api: str, path: str, token: str, site_info: CommentedMap, sign_key: str,
              method: str = "get", params: dict = None, json: dict = None,
              ua: str = "", proxies: Any = None) -> Tuple[Optional[dict], int]:
        """
        发起网页接口请求并解析 JSON。

        :param sign_key: 签名密钥；空串表示该接口免签名（auth/sign）
        :param ua: 覆盖请求 UA；空串用站点配置的 UA
        :param proxies: 覆盖请求代理；None 用站点代理设置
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
        ua = str(ua or site_info.get("ua") or "").strip()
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
                                  proxies=self._request_proxies(site_info, proxies))
            if method == "post":
                res = client.post_res(url=f"{api}{path}", json=json or {}, raise_exception=True)
            else:
                res = client.get_res(url=f"{api}{path}", params=params, raise_exception=True)
        except Exception as err:
            logger.error(f"{site_info.get('name')} 网页接口请求异常：{path} {str(err)}")
            return None, 0
        if res is None:
            return None, 0
        if res.status_code == self._idle_locked_code:
            # 站点把整个登录态锁住了：重试与登录回退都只会重复同一次失败。
            raise _IdleLocked()
        try:
            payload = res.json()
        except ValueError:
            payload = None
        return (payload if isinstance(payload, dict) else None), res.status_code

    @staticmethod
    def _request_proxies(site_info: CommentedMap, proxies: Any = None) -> Any:
        """带 token 的提交沿用解盾出口；其余请求按站点代理设置。"""
        return proxies if proxies is not None else (settings.PROXY if site_info.get("proxy") else None)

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
