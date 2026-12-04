"""已登录但签到未确认时的页面摘要：只写结构特征，不泄露个人信息，足以定位站点形态。"""

from pathlib import Path

from app.plugins.autosignin.result import page_summary

_FIXTURES = Path(__file__).parent / "fixtures" / "sites"


def _page(name):
    return (_FIXTURES / name).read_text()


def test_summary_names_title_headings_and_signin_markers():
    """摘要包含状态码、地址、标题、可见标题、签到入口与各形态开关。"""
    summary = page_summary(_page("ourbits_turnstile_form.html"), 200, "https://ourbits.club/attendance.php")
    assert summary.startswith("页面摘要 status=200 url=https://ourbits.club/attendance.php")
    assert "title=OurBits :: 签到 - Powered by NexusPHP" in summary
    assert "headings=签到" in summary
    assert "attendance_links=attendance.php" in summary
    assert "cf_turnstile=yes" in summary
    assert "slide_gate=no" in summary
    assert "captcha_img=0" in summary
    assert "login_ev=yes" in summary
    assert "forms=1" in summary


def test_summary_distinguishes_captcha_form_and_slide_gate():
    assert "captcha_img=1" in page_summary(_page("playlet_captcha_form.html"))
    assert "slide_gate=yes" in page_summary(_page("freefarm_slide_gate.html"))
    assert "slide_gate=no" in page_summary(_page("freefarm_signed_page.html"))


def test_summary_omits_optional_fields_and_handles_unparsed_html():
    assert page_summary("<h2>签到成功</h2>").startswith("页面摘要 len=13")
    # 空源码解析不出文档时标 unparsed。
    assert page_summary("", 200, "https://x/") == "页面摘要 status=200 url=https://x/ len=0 html=unparsed"


def test_summary_never_contains_personal_data():
    """摘要不写整页内容，用户名、ID、魔力值等不会出现。"""
    summary = page_summary(_page("uhddolby_signed_page.html"), 200, "https://www.uhddolby.com/attendance.php")
    assert "userdetails" not in summary and "myUserId" not in summary
    assert "鲸币" not in summary and "user" not in summary
