"""签到表单内的 Turnstile 容器检测：只认容器型，且必须定位到签到表单。"""

import pytest

from app.plugins.autosignin.result import TurnstileForm, find_turnstile_form

_LOGIN = '<a href="logout.php">退出</a>'
_SITEKEY = "0x4AAAAAAA_signin_sitekey"
_LOGIN_SITEKEY = "0x4AAAAAAA_login_sitekey"


def container(sitekey=_SITEKEY, **attrs):
    """生成容器型 Turnstile 容器，属性按 data-* 形式输出。"""
    extra = "".join(f' data-{key.replace("_", "-")}="{value}"' for key, value in attrs.items())
    return f'<div class="cf-turnstile" data-sitekey="{sitekey}"{extra}></div>'


def test_container_in_signin_form_is_described():
    """签到表单内的容器要带出表单绝对地址、sitekey、动作参数、响应字段名与隐藏字段。"""
    page = (_LOGIN
            + '<form id="frmSignin" action="/attendance.php" method="post">'
            + '<input type="hidden" name="csrf_token" value="abc">'
            + '<input type="hidden" name="action" value="sign">'
            + container(action="signin", cdata="user-42", response_field_name="cf_token")
            + '<input type="submit" value="签到"></form>')
    assert find_turnstile_form(page, "https://pt.example/tracker/attendance.php") == TurnstileForm(
        form_action="https://pt.example/attendance.php",
        sitekey=_SITEKEY,
        action="signin",
        cdata="user-42",
        response_field="cf_token",
        hidden_inputs={"csrf_token": "abc", "action": "sign"},
    )


def test_relative_action_resolves_against_page_url():
    """表单地址按页面地址补全；未给页面地址时保留原样。"""
    page = '<form action="attendance.php?cmd=sign">' + container() + "</form>"
    assert find_turnstile_form(page, "https://pt.example/index.php").form_action == "https://pt.example/attendance.php?cmd=sign"
    assert find_turnstile_form(page).form_action == "attendance.php?cmd=sign"


def test_response_field_falls_back_to_hidden_input_then_default():
    """容器未声明响应字段名时查表单内名字含 turnstile 的隐藏字段，再缺省 cf-turnstile-response。"""
    declared = '<form action="attendance.php">' + container(response_field_name="my-response") + "</form>"
    assert find_turnstile_form(declared).response_field == "my-response"
    hidden = ('<form action="attendance.php">' + container()
              + '<input type="hidden" name="cf-turnstile-response" value=""></form>')
    assert find_turnstile_form(hidden).response_field == "cf-turnstile-response"
    named = ('<form action="attendance.php">' + container()
             + '<input type="hidden" name="turnstile_response" value=""></form>')
    assert find_turnstile_form(named).response_field == "turnstile_response"
    bare = "<form action=\"attendance.php\">" + container() + "</form>"
    assert find_turnstile_form(bare).response_field == "cf-turnstile-response"


def test_signin_form_wins_over_login_form_container():
    """页面同时有登录框与签到框时，取签到表单内的容器并显式带出其 sitekey。"""
    page = ('<form action="takelogin.php" method="post"><input type="password" name="password">'
            + container(_LOGIN_SITEKEY) + "</form>"
            + '<form action="attendance.php" method="post">' + container() + "</form>")
    form = find_turnstile_form(page, "https://pt.example/attendance.php")
    assert form.sitekey == _SITEKEY and form.form_action == "https://pt.example/attendance.php"
    # 登录表单排在后面时同样不能拿错。
    reversed_page = ('<form action="attendance.php" method="post">' + container() + "</form>"
                     + '<form action="takelogin.php"><input type="password">' + container(_LOGIN_SITEKEY) + "</form>")
    assert find_turnstile_form(reversed_page, "https://pt.example/").sitekey == _SITEKEY


@pytest.mark.parametrize("page", [
    _LOGIN + "<span>今日已签到</span>",
    _LOGIN + '<form action="attendance.php"><input type="submit" value="签到"></form>',
    # 容器不在任何表单内（显式渲染型，票 10）与无 sitekey 的容器都不算容器型。
    _LOGIN + container(),
    _LOGIN + '<form action="attendance.php"><div class="cf-turnstile"></div></form>',
    _LOGIN + '<form action="attendance.php"><div class="cf-turnstile" data-sitekey=""></div></form>',
    "",
])
def test_pages_without_container_in_a_form_return_none(page):
    """无容器、容器不在表单内或无 sitekey 时返回 None，流程回到原逻辑。"""
    assert find_turnstile_form(page, "https://pt.example/attendance.php") is None


def test_optional_action_and_cdata_default_to_empty():
    """容器未声明 action / cdata 时以空串交给门面，由门面按契约处理。"""
    form = find_turnstile_form('<form action="attendance.php">' + container() + "</form>")
    assert (form.action, form.cdata, form.hidden_inputs) == ("", "", {})


def test_site_result_code_defaults_empty_and_keeps_legacy_shape():
    """SiteResult 新增可选 code，默认空串；四元构造与解包保持兼容。"""
    from app.plugins.autosignin.result import SiteResult

    legacy = SiteResult("测试站", "签到成功", True, True)
    assert legacy.code == "" and legacy.completed
    coded = SiteResult("测试站", "签到失败，解盾服务繁忙", False, False, "queue_full")
    assert coded.code == "queue_full" and not coded.completed
    assert len(legacy) == len(coded) == 5


def test_coded_failure_message_is_classified_without_crash():
    """带 code 的失败文案进入通知分类时不崩，且不被误归为登录失效。"""
    from app.plugins.autosignin.notification import build_notification_content
    from app.plugins.autosignin.result import SiteResult, merge_failure_messages

    message = "签到失败，Turnstile 解盾服务繁忙，请稍后重试"
    assert merge_failure_messages(message) == "Turnstile 解盾服务繁忙，请稍后重试"
    content = build_notification_content("2026-12-01", "签到",
                                         [SiteResult("测试站", message, False, False, "queue_full")],
                                         1, [1], [1])
    titles = [block.title or "" for block in content.blocks[3:-1]]
    assert titles == [message.removeprefix("签到失败，")]
