"""海棠签到：action=sign 入口、脚本跳转里的 msg 判定与已签到落地页。"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from app.plugins.autosignin import AutoSignIn
from app.plugins.autosignin.sites.haitang import HaiTang
from ruamel.yaml import CommentedMap

_FIXTURES = Path(__file__).parent / "fixtures" / "sites"
_SITE = CommentedMap(name="海棠", url="https://www.htpt.cc/", cookie="c_secure_uid=1; c_secure_pass=x",
                     ua="MoviePilot-Test", proxy=False, render=False, timeout=15)


def _page(name):
    return (_FIXTURES / name).read_text()


def _response(text, status=200, url="https://www.htpt.cc/attendance.php?action=sign"):
    return SimpleNamespace(status_code=status, text=text, content=text.encode(), url=url)


@pytest.mark.parametrize("url", ["https://www.htpt.cc/", "https://htpt.cc", "https://htpt.cc/attendance.php"])
def test_domain_selects_special_handler(url):
    """海棠域名必须在插件分派入口命中专用处理器，不再走通用 attendance.php 流程。"""
    plugin = object.__new__(AutoSignIn)
    plugin._site_schema = [HaiTang]
    assert plugin._AutoSignIn__build_class(url) is HaiTang


@pytest.mark.parametrize("url", ["https://other.example/", "https://htpt.cc.example.com/"])
def test_unrelated_domain_does_not_match(url):
    assert HaiTang.match(url) is False


def test_sign_entry_carries_action_and_success_is_read_from_redirect_message():
    """签到入口必须是 attendance.php?action=sign；成功文案从跳转脚本的 msg 参数解码。"""
    with patch("app.plugins.autosignin.sites.haitang.RequestUtils") as factory:
        factory.return_value.get_res.return_value = _response(_page("haitang_sign_redirect.html"))
        assert HaiTang().signin(_SITE) == (True, "签到成功，签到成功！连续签到 1 天，获得魔力值 10。断签后已从第 1 天重新计算")
    assert factory.call_args.kwargs["cookies"] == _SITE["cookie"]
    assert factory.return_value.get_res.call_args.kwargs["url"] == "https://www.htpt.cc/attendance.php?action=sign"


@pytest.mark.parametrize(("msg", "expected"), [
    ("签到成功！连续签到 1 天，获得魔力值 10。", (True, "签到成功，签到成功！连续签到 1 天，获得魔力值 10。")),
    ("今日已签到，请勿重复签到", (True, "签到成功，今日已签到，请勿重复签到")),
    ("签到失败，请先完成人机验证", (False, "签到失败，签到失败，请先完成人机验证")),
])
def test_redirect_message_classification(msg, expected):
    """跳转 msg 的成功、已签到与失败三类文案分别落成对应结果。"""
    from urllib.parse import quote_plus
    page = f'<script>window.location.href = "attendance.php?msg={quote_plus(msg)}";</script>'
    with patch("app.plugins.autosignin.sites.haitang.RequestUtils") as factory:
        factory.return_value.get_res.return_value = _response(page)
        assert HaiTang().signin(_SITE) == expected


def test_unknown_redirect_message_is_not_success():
    """站点换了文案且既不像成功也不像失败时不当成功，原文带出来供排查。"""
    page = '<script>window.location.href="attendance.php?msg=%E8%AF%B7%E7%A8%8D%E5%90%8E%E5%86%8D%E8%AF%95";</script>'
    with patch("app.plugins.autosignin.sites.haitang.RequestUtils") as factory:
        factory.return_value.get_res.return_value = _response(page)
        state, message = HaiTang().signin(_SITE)
    assert state is False and message == "签到失败，签到接口返回：请稍后再试"


def test_signed_landing_page_without_redirect_confirms_today():
    """没有跳转脚本时按落地页的当天完成提示确认；日历图例里的「已签到」不是凭据。"""
    with patch("app.plugins.autosignin.sites.haitang.RequestUtils") as factory:
        factory.return_value.get_res.return_value = _response(_page("haitang_signed_page.html"))
        assert HaiTang().signin(_SITE) == (True, "今日已签到")


def test_logged_in_page_without_result_is_unconfirmed_not_success():
    """已登录但既无跳转 msg 也无完成文案：按未确认失败，不推断成功。"""
    page = '<a href="logout.php">退出</a><h1>每日签到</h1><table><tr><td class="att-cell att-signed">1</td></tr></table>'
    with patch("app.plugins.autosignin.sites.haitang.RequestUtils") as factory:
        factory.return_value.get_res.return_value = _response(page)
        state, message = HaiTang().signin(_SITE)
    assert state is False and message == "签到失败，签到接口未返回结果文案"


@pytest.mark.parametrize(("page", "status", "message"), [
    ("", 200, "签到失败，站点返回空页面"),
    ("<html>Just a moment...</html>", 403, "签到失败，状态码：403！"),
    ('<a href="login.php">登录</a><form action="takelogin.php"><input type="password"></form>', 200, "签到失败，Cookie已失效"),
])
def test_transport_and_login_failures(page, status, message):
    with patch("app.plugins.autosignin.sites.haitang.RequestUtils") as factory:
        factory.return_value.get_res.return_value = _response(page, status=status)
        assert HaiTang().signin(_SITE) == (False, message)


def test_missing_cookie_is_configuration_problem():
    assert HaiTang().signin(CommentedMap(name="海棠", url="https://www.htpt.cc/", cookie="")) == \
        (False, "签到失败，未配置站点地址或Cookie")
