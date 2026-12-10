import re
import time
from typing import Optional, Tuple
from urllib.parse import urljoin

from lxml import etree
from ruamel.yaml import CommentedMap

from app.sdk.config import settings
from app.adapters.external.ocr import OcrHelper
from app.sdk.logging import logger
from app.plugins.autosignin.result import has_login_evidence, has_signin_evidence, is_challenge_page, page_summary
from app.plugins.autosignin.sites import _ISiteSigninHandler
from app.sdk.network import RequestUtils
from app.sdk.utilities import StringUtils

# 单站签到总时长下限（秒），实际预算随站点超时放宽。
MAX_DURATION = 90
# 轮次上限：每轮至多提交一次，验证码错误与识别失败都换新图重来。
MAX_SUBMITS = 3
# 单张验证码图最多识别次数，读不出就换图。
CAPTCHA_ATTEMPTS_PER_IMAGE = 4
# 验证码识别总次数上限，换图重试不放大公共 OCR 的调用量。
MAX_CAPTCHA_CALLS = 2 * CAPTCHA_ATTEMPTS_PER_IMAGE
# NexusPHP 验证码为六位字符。
CAPTCHA_LENGTH = 6
# 站点判定验证码无效时重新取整张表单的提示特征。
CAPTCHA_HINTS = ('验证码', 'captcha', 'imagehash')


def _response_cookies(response) -> dict:
    """读取响应下发的 cookie，兼容请求库的 cookie jar 与普通字典。"""
    jar = getattr(response, "cookies", None)
    if not jar:
        return {}
    get_dict = getattr(jar, "get_dict", None)
    return dict(get_dict()) if callable(get_dict) else dict(jar)


class _NexusCaptcha(_ISiteSigninHandler):
    """
    NexusPHP 图片验证码签到：签到表单直接在 attendance.php 内，验证码图与 imagehash 绑定会话，
    提交到同一地址后页面直接给出当天结果。

    皇后（open.cd）与天空（hdsky.me）各自有专用接口与处理器，不走这里。
    """
    # 匹配的站点Url，每一个实现类都需要设置为自己的站点Url；子类必须覆盖。
    site_url = ""
    # 签到表单所在页面，按站点地址补全。
    _signin_path = "attendance.php"
    # 验证码图片地址，按页面 img 的 src 取，缺省为 NexusPHP 的 image.php。
    _image_path = "image.php"

    @classmethod
    def match(cls, url: str) -> bool:
        """
        根据站点Url判断是否匹配当前站点签到类，大部分情况使用默认实现即可
        :param url: 站点Url
        :return: 是否匹配，如匹配则会调用该类的signin方法
        """
        return True if cls.site_url and StringUtils.url_equal(url, cls.site_url) else False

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
        if site_info.get("render"):
            return False, "签到失败，浏览器仿真不能代识别验证码，请关闭该站点浏览器仿真"
        budget = max(MAX_DURATION, int(timeout) + 30)
        deadline = time.monotonic() + budget
        proxies = settings.PROXY if proxy else None

        signin_url = urljoin(site_url, self._signin_path)
        message = '签到失败，获取签到参数失败'
        captcha_calls = 0
        # 站点判验证码无效时 imagehash 一并作废，换新图重新识别，提交次数受限。
        for attempt in range(1, MAX_SUBMITS + 1):
            if time.monotonic() > deadline:
                message = f'签到失败，单站签到超时（超过 {int(budget)} 秒）'
                break
            page_res = self._get(signin_url, site_cookie, ua, proxies, timeout, deadline)
            if page_res is None:
                message = '签到失败，无法打开网站！'
                break
            if page_res.status_code != 200:
                message = f'签到失败，状态码：{page_res.status_code}！'
                break
            html_text = page_res.text or ""
            if not html_text:
                message = '签到失败，站点返回空页面'
                break
            if is_challenge_page(html_text):
                message = '签到失败，站点被Cloudflare防护，请打开站点浏览器仿真'
                break
            if "login.php" in html_text:
                logger.error(f"{site} 签到失败，Cookie已失效")
                return False, '签到失败，Cookie已失效'

            # NexusPHP 原生 attendance.php 是「GET 即签到」；当天首次 GET 已签完时页面直接是成功页。
            if has_signin_evidence(html_text):
                logger.info(f"{site} 签到成功，已确认站点返回的签到状态")
                return True, '签到成功'

            form = self._captcha_form(html_text, signin_url)
            if form is None:
                if not has_login_evidence(html_text):
                    message = '签到失败，未识别到登录状态'
                    break
                logger.warning(f"{site} 已登录但签到页未找到验证码表单 {page_summary(html_text, 200, signin_url)}")
                message = '签到失败，签到页面未找到验证码表单'
                break
            image_url, imagehash, hidden_inputs = form

            # 站点把答案写在签到页脚本里时（思齐）直接取用，不再花费一次 OCR 调用。
            captcha = self._page_captcha(html_text, imagehash)
            if captcha:
                logger.debug(f"{site} 签到页内联验证码：{captcha}")
            else:
                remaining_calls = MAX_CAPTCHA_CALLS - captcha_calls
                captcha, used = self._captcha_text(site, image_url, site_cookie, ua, deadline, remaining_calls)
                captcha_calls += used
            if not captcha:
                message = '签到失败：未获取到验证码'
                if attempt < MAX_SUBMITS and captcha_calls < MAX_CAPTCHA_CALLS:
                    logger.info(f'{site} 未识别到六位验证码，重新获取签到表单（第 {attempt + 1} 轮）')
                    continue
                break
            if time.monotonic() > deadline:
                message = f'签到失败，单站签到超时（超过 {int(budget)} 秒）'
                break

            # 站点在 GET 时轮换的会话 cookie 以响应为准；不修改用户保存的配置。
            cookie = self._merged_cookie(site_cookie, page_res)
            data = {**hidden_inputs, 'imagehash': imagehash, 'imagestring': captcha}
            sign_res = RequestUtils(cookies=cookie, ua=ua, proxies=proxies,
                                    timeout=self._request_timeout(timeout, deadline),
                                    referer=signin_url).post_res(url=signin_url, data=data)
            if sign_res is None:
                message = '签到失败，签到接口请求失败：未收到响应'
                break
            if sign_res.status_code != 200:
                message = f'签到失败，签到接口返回 HTTP {sign_res.status_code}：{self._response_summary(sign_res.text)}'
                break
            sign_html = sign_res.text or ""
            if is_challenge_page(sign_html):
                message = '签到失败，站点被Cloudflare防护，请打开站点浏览器仿真'
                break
            if has_signin_evidence(sign_html):
                logger.info(f"{site} 签到成功")
                return True, self._success_message(sign_html)
            reason = self._response_summary(sign_html)
            message = f'签到失败，签到接口返回：{reason}'
            if attempt < MAX_SUBMITS and any(hint in reason.lower() for hint in CAPTCHA_HINTS):
                logger.info(f'{site} 验证码校验未通过，重新获取签到表单（第 {attempt + 1} 次提交）')
                continue
            break

        logger.error(f"{site} {message}")
        return False, message

    @classmethod
    def _captcha_form(cls, html_text: str, page_url: str) -> Optional[Tuple[str, str, dict]]:
        """
        定位验证码签到表单，返回 (验证码图地址, imagehash, 表单内其他隐藏字段)。

        只认同时带 imagehash 隐藏字段与验证码图片的表单；当天已签到或站点换了形态时返回 None。
        """
        document = etree.HTML(html_text)
        if document is None:
            return None
        for form in document.xpath("//form"):
            imagehash = form.xpath(".//input[@type='hidden' and @name='imagehash']/@value")
            images = form.xpath(".//img[contains(@src, 'image.php')]/@src")
            if not imagehash or not images:
                continue
            hidden = {node.get("name"): node.get("value") or ""
                      for node in form.xpath(".//input[@type='hidden' and @name and @name != 'imagehash']")}
            return urljoin(page_url, images[0]), imagehash[0], hidden
        return None

    @classmethod
    def _page_captcha(cls, html_text: str, imagehash: str) -> str:
        """
        从签到页正文里取验证码答案：默认站点没有这个泄露，返回空串让调用方走 OCR。

        :param html_text: 签到页正文
        :param imagehash: 表单里与验证码图绑定的 imagehash
        :return: 页面内联的答案；取不到时为空串
        """
        return ""

    @staticmethod
    def _merged_cookie(site_cookie: str, page_res) -> str:
        """保留认证 Cookie，同名值以本次签到页下发的值为准。"""
        cookies = dict(part.strip().split('=', 1) for part in (site_cookie or '').split(';') if '=' in part)
        cookies.update(_response_cookies(page_res))
        return '; '.join(f'{key}={value}' for key, value in cookies.items())

    @staticmethod
    def _get(url: str, cookie: str, ua: str, proxies, timeout: int, deadline: float):
        """读取页面；未收到响应或 5xx 时原地重试一次，其余 HTTP 错误不重试。"""
        page_res = None
        for index in range(2):
            page_res = RequestUtils(cookies=cookie, ua=ua, proxies=proxies,
                                    timeout=_NexusCaptcha._request_timeout(timeout, deadline)).get_res(url=url)
            if page_res is not None and page_res.status_code < 500:
                break
            if index == 0:
                time.sleep(1)
        return page_res

    @staticmethod
    def _request_timeout(configured, deadline: float) -> int:
        """
        按剩余时长收紧单次请求超时，避免重试突破单站总预算。

        :param configured: 站点配置的请求超时
        :param deadline: 单站签到截止的单调时钟
        :return: 不小于 1 秒且不超过配置值的超时
        """
        remaining = deadline - time.monotonic()
        return max(1, min(int(configured or 20), int(remaining)))

    @staticmethod
    def _captcha_text(site: str, image_url: str, cookie: str, ua: str, deadline: float, limit: int) -> Tuple[str, int]:
        """
        同一张验证码图在剩余次数内最多识别 CAPTCHA_ATTEMPTS_PER_IMAGE 次，返回六位结果与已用次数。
        """
        attempts = min(CAPTCHA_ATTEMPTS_PER_IMAGE, max(limit, 0))
        for times in range(attempts):
            if time.monotonic() > deadline:
                logger.info(f"{site} 验证码识别超时，停止识别")
                return '', times
            ocr_result = OcrHelper().get_captcha_text(image_url=image_url, cookie=cookie, ua=ua)
            logger.debug(f"OCR识别 {site} 验证码：{ocr_result}")
            if ocr_result and len(str(ocr_result)) == CAPTCHA_LENGTH:
                logger.info(f"OCR识别 {site} 验证码成功：{ocr_result}")
                return str(ocr_result), times + 1
            logger.debug(f"OCR识别 {site} 验证码失败，正在进行重试，目前重试次数：{times + 1}")
            if times + 1 < attempts:
                time.sleep(1)
        return '', attempts

    @staticmethod
    def _response_summary(text: str) -> str:
        """
        提取简短可读的响应摘要，避免输出整页 HTML、脚本或表单属性。
        """
        html = etree.HTML(text or '')
        if html is not None:
            # 优先取签到区块标题（如「签到成功」），其次取正文文本。
            headings = html.xpath('//h1//text() | //h2//text()')
            body = ' '.join(html.xpath('//text()[not(ancestor::script or ancestor::style)]'))
            text = ' '.join(' '.join(headings).split() + [' '] + body.split())
        return ' '.join((text or '').split())[:200] or '空响应'

    @staticmethod
    def _success_message(html_text: str) -> str:
        """从成功页取「这是您的第 N 次签到…」一句作为结果，取不到时用通用文案。"""
        paragraph = re.search(r"<p>\s*(这是您的第.*?)</p>", html_text, re.DOTALL)
        if not paragraph:
            return '签到成功'
        plain = ' '.join(re.sub(r"<[^>]+>", "", paragraph.group(1)).split())
        # 只取结果句，去掉补签提示与排名等附带说明。
        plain = plain.split('。', 1)[0].strip(' 。')
        return f"签到成功，{plain}" if plain else '签到成功'


class PlayLet(_NexusCaptcha):
    """PlayLet 签到：NexusPHP 图片验证码，表单与提交都在 attendance.php。"""
    site_url = "playlet.cc"
