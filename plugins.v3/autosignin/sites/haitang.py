import re
from typing import Tuple
from urllib.parse import parse_qs, urljoin, urlsplit

from ruamel.yaml import CommentedMap

from app.sdk.config import settings
from app.sdk.logging import logger
from app.plugins.autosignin.result import has_login_evidence, has_signin_evidence, is_challenge_page, page_summary
from app.plugins.autosignin.sites import _ISiteSigninHandler
from app.sdk.network import RequestUtils
from app.sdk.utilities import StringUtils


class HaiTang(_ISiteSigninHandler):
    """
    海棠签到：签到入口带 action=sign，站点用脚本跳转把结果文案放在 msg 参数里。

    不带参数的 attendance.php 只显示日历、不执行签到，通用流程因此只能得到「登录成功，签到未确认」。
    """
    # 匹配的站点Url，每一个实现类都需要设置为自己的站点Url
    site_url = "htpt.cc"

    # 签到动作参数，首页「签到」链接即 attendance.php?action=sign。
    _sign_query = "action=sign"
    # 脚本跳转里携带的站点文案：attendance.php?msg=...，成功与失败原因都放在这里。
    _redirect_message = re.compile(r"window\.location(?:\.href)?\s*=\s*[\"']([^\"']+)[\"']", re.IGNORECASE)
    # 成功文案（已签到当日再签也带「已签到」字样，同样视为当天完成）。
    _succeed_regex = re.compile(r"签到成功|已经?签到|已签到")
    _failure_regex = re.compile(r"签到失败|请先|失败")
    # 已签到态落地页上的完成提示；日历图例里的「已签到」不是当天凭据，交给 has_signin_evidence 把关。
    _signed_hint = "今日已签到"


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
        timeout = site_info.get("timeout")
        if not site_url or not site_cookie:
            logger.warn(f"未配置 {site} 的站点地址或Cookie，无法签到")
            return False, '签到失败，未配置站点地址或Cookie'

        sign_url = urljoin(site_url, "attendance.php") + "?" + self._sign_query
        logger.info(f"开始站点签到：{site}，地址：{sign_url}")
        try:
            res = RequestUtils(cookies=site_cookie,
                               ua=ua,
                               proxies=settings.PROXY if proxy else None,
                               timeout=timeout or 20).get_res(url=sign_url)
        except Exception as e:
            logger.warn(f"{site} 签到请求异常：{e}")
            return False, f"签到失败：{e}"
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

        message = self._redirect_message.search(html_text)
        if message:
            text = self._decode_message(message.group(1))
            if self._succeed_regex.search(text):
                logger.info(f"{site} 签到成功：{text}")
                return True, f"签到成功，{text}" if text else '签到成功'
            if self._failure_regex.search(text):
                logger.error(f"{site} 签到失败：{text}")
                return False, f'签到失败，{text}'
            # 站点换了文案且两者都不命中：不当成功，把原文带出来供排查。
            logger.warning(f"{site} 签到返回未知文案：{text}")
            return False, f'签到失败，签到接口返回：{text or "未返回可识别的结果"}'

        # 没有跳转脚本：已签到当日再访问 sign 入口可能直接落地，按当天完成提示确认。
        if has_login_evidence(html_text) and has_signin_evidence(html_text):
            logger.info(f"{site} 今日已签到")
            return True, '今日已签到'
        if not has_login_evidence(html_text):
            return False, '签到失败，未识别到登录状态'
        logger.warning(f"{site} 签到入口未返回结果文案 {page_summary(html_text, 200, sign_url)}")
        return False, '签到失败，签到接口未返回结果文案'


    @classmethod
    def _decode_message(cls, target: str) -> str:
        """从跳转目标里取出 msg 参数并解码；没有 msg 时返回去掉参数的路径。"""
        query = parse_qs(urlsplit(target).query)
        values = query.get("msg") or []
        return values[0].strip() if values else urlsplit(target).path.strip("/")
