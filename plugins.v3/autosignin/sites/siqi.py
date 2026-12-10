# -*- coding: utf-8 -*-
import re

from app.plugins.autosignin.sites.nexuscaptcha import _NexusCaptcha


class SiQi(_NexusCaptcha):
    """
    思齐（si-qi.xyz，思齐高清图书站）签到：NexusPHP 图片验证码表单，表单与提交都在 attendance.php。

    与 PlayLet 同形，差别在验证码：站点为了给浏览器自动填表，把答案直接写在签到页脚本里
    （`var captchaString = 'EB4PH3'`），与 imagehash 一起提交即可，无需识别图片。页面形态变化、
    取不到内联答案时回退宿主 OCR 识别验证码图。
    """

    # 匹配的站点Url，每一个实现类都需要设置为自己的站点Url
    site_url = "si-qi.xyz"

    # 内联答案只认六位字母数字，避免把空串、占位串或注释里的示例当答案提交。
    _inline_captcha = re.compile(r"captchaString\s*=\s*['\"](?P<code>[A-Za-z0-9]{6})['\"]")

    @classmethod
    def _page_captcha(cls, html_text: str, imagehash: str) -> str:
        """
        读取签到页脚本里内联的验证码答案。

        站点不再泄露答案（或改成其他变量名）时返回空串，由 `_NexusCaptcha` 回退 OCR。

        :param html_text: 签到页正文
        :param imagehash: 表单里与验证码图绑定的 imagehash，内联答案与它同批下发
        :return: 六位验证码；取不到时为六位以内的空串
        """
        match = cls._inline_captcha.search(html_text or "")
        return match.group("code") if match else ""
