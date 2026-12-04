from typing import Tuple
from urllib.parse import urljoin

from ruamel.yaml import CommentedMap

from app.sdk.config import settings
from app.sdk.logging import logger
from app.plugins.autosignin.result import (detect_slide_gate, has_login_evidence, has_signin_evidence,
                                           is_challenge_page, page_summary, slide_gate_token_url)
from app.plugins.autosignin.sites import _ISiteSigninHandler
from app.sdk.network import RequestUtils
from app.sdk.utilities import StringUtils


class FreeFarm(_ISiteSigninHandler):
    """
    自由农场签到：签到页前有站点自建的「滑动认证」门控，通过后下发一天的 cookie 才放行签到页。

    门控的滑块只是前端装饰：拖到底后脚本 GET 一个写死的 set_access_token 地址换 cookie，没有轨迹或图像校验，
    插件直接请求该地址即可。门控脚本地址每次下发都可能变化，必须从门控页现取。
    """
    # 匹配的站点Url，每一个实现类都需要设置为自己的站点Url
    site_url = "pt.0ff.cc"

    # 门控形态变化、取不到换 cookie 地址时的失败文案，归「页面或接口解析异常」类。
    _gate_changed = "签到失败，滑动认证形态已变化，暂不支持"

    @classmethod
    def match(cls, url: str) -> bool:
        """
        根据站点Url判断是否匹配当前站点签到类，大部分情况使用默认实现即可
        :param url: 站点Url
        :return: 是否匹配，如匹配则会调用该类的signin方法
        """
        return True if StringUtils.url_equal(url, cls.site_url) else False

    def signin(self, site_info: CommentedMap) -> Tuple[bool, str]:
        """
        执行签到操作
        :param site_info: 站点信息，含有站点Url、站点Cookie、UA等信息
        :return: 签到结果信息
        """
        site = site_info.get("name")
        site_url = site_info.get("url")
        site_cookie = site_info.get("cookie")
        ua = site_info.get("ua")
        proxy = site_info.get("proxy")
        timeout = site_info.get("timeout") or 20
        if not site_url or not site_cookie:
            logger.warn(f"未配置 {site} 的站点地址或Cookie，无法签到")
            return False, '签到失败，未配置站点地址或Cookie'

        # 站点开启了浏览器仿真时页面源码是 DOM 序列化，拿不到门控脚本地址，与 Turnstile 分支同样直接报不支持。
        if site_info.get("render"):
            return False, "签到失败，浏览器仿真不能代过滑动认证，请关闭该站点浏览器仿真"

        checkin_url = urljoin(site_url, "attendance.php")
        proxies = settings.PROXY if proxy else None
        # 门控 cookie 由响应 Set-Cookie 下发，用同一会话带着它重访签到页；用户配置的 Cookie 原样作为起点。
        session = RequestUtils(cookies=site_cookie, ua=ua, proxies=proxies, use_session=True, timeout=timeout)
        try:
            res = session.get_res(url=checkin_url)
            if res is None:
                return False, '签到失败，无法打开网站！'
            if res.status_code != 200:
                return False, f'签到失败，状态码：{res.status_code}！'
            html_text = res.text or ""
            if not html_text:
                return False, '签到失败，站点返回空页面'
            if is_challenge_page(html_text):
                return False, '签到失败，站点被Cloudflare防护，请打开站点浏览器仿真'
            if "login.php" in html_text:
                logger.error(f"{site} 签到失败，Cookie已失效")
                return False, '签到失败，Cookie已失效'

            script_src = detect_slide_gate(html_text)
            if script_src:
                passed = self._pass_gate(session, site, checkin_url, script_src, timeout)
                if passed is not True:
                    return False, passed
                # 门控通过后重访签到页；GET 即签到，页面直接给出当天结果。
                res = session.get_res(url=checkin_url)
                if res is None:
                    return False, '签到失败，通过滑动认证后无法打开签到页'
                if res.status_code != 200:
                    logger.warn(f"{site} 通过滑动认证后签到页状态码 {res.status_code}")
                    return False, self._gate_changed if res.status_code == 403 else f'签到失败，状态码：{res.status_code}！'
                html_text = res.text or ""
                if detect_slide_gate(html_text):
                    # 换 cookie 后仍是门控页：换 cookie 地址没生效，不能无限重试。
                    logger.warning(f"{site} 通过滑动认证后仍返回滑动认证页")
                    return False, self._gate_changed

            return self._result(site, html_text)
        except Exception as e:
            logger.warn(f"{site} 签到失败：{e}")
            return False, f'签到失败：{e}'
        finally:
            session.close()

    def _pass_gate(self, session: RequestUtils, site: str, page_url: str, script_src: str, timeout: int):
        """
        取门控脚本并请求换 cookie 地址；成功返回 True，失败返回失败文案。

        :param session: 已访问过门控页的会话
        :param site: 站点名称，用于日志
        :param page_url: 门控页地址，脚本地址为相对路径时据此补全
        :param script_src: 门控页里引用的门控脚本地址
        :param timeout: 请求超时
        :return: True 表示门控已通过；否则为给用户看的失败文案
        """
        script_url = urljoin(page_url, script_src)
        script_res = session.get_res(url=script_url)
        if script_res is None or script_res.status_code != 200 or not script_res.text:
            logger.warn(f"{site} 滑动认证脚本获取失败：{script_url} status={getattr(script_res, 'status_code', '-')}")
            return self._gate_changed
        token_url, cookie_name = slide_gate_token_url(script_res.text, page_url)
        if not token_url or not cookie_name:
            logger.warning(f"{site} 滑动认证脚本里未找到换 cookie 地址：{script_url}")
            return self._gate_changed
        token_res = session.get_res(url=token_url)
        if token_res is None or token_res.status_code != 200:
            logger.warn(f"{site} 滑动认证换 cookie 请求失败 status={getattr(token_res, 'status_code', '-')}")
            return "签到失败，滑动认证未通过，请稍后重试"
        # 换 cookie 地址以 200 响应但不一定下发 cookie；会话 jar 里没有它时重访仍是门控页。
        issued = (token_res.cookies or {}).get(cookie_name) if hasattr(token_res.cookies, "get") else None
        logger.info(f"{site} 滑动认证已通过，cookie={'已下发' if issued else '未见下发'}")
        return True

    @staticmethod
    def _result(site: str, html_text: str) -> Tuple[bool, str]:
        """按当天完成证据判定签到页；门控已过但仍无结果文案时保留未确认，不推断成功。"""
        if has_signin_evidence(html_text):
            logger.info(f"{site} 签到成功，已确认站点返回的签到状态")
            return True, '签到成功'
        if not has_login_evidence(html_text):
            return False, '签到失败，未识别到登录状态'
        logger.warning(f"{site} 登录成功但签到页未出现完成文案 {page_summary(html_text)}")
        return False, '签到失败，签到页面未返回结果文案'
