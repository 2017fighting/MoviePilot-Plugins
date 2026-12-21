"""签到页内的 Turnstile 检测：容器型、脚本显式渲染型，以及门控型 / 关闭隐藏字段等报不支持的情形。"""

import pytest

from app.plugins.autosignin.result import (TURNSTILE_DEFAULT_RESPONSE_FIELD, TurnstileDetection, TurnstileForm,
                                           detect_turnstile_shape, find_turnstile_form)

_LOGIN = '<a href="logout.php">退出</a>'
_SITEKEY = "0x4AAAAAAA_signin_sitekey"
_LOGIN_SITEKEY = "0x4AAAAAAA_login_sitekey"
_PAGE = "https://pt.example/attendance.php"
_SIGNIN_FORM = "https://pt.example/attendance.php"


def container(sitekey=_SITEKEY, **attrs):
    """生成容器型 Turnstile 容器，属性按 data-* 形式输出。"""
    extra = "".join(f' data-{key.replace("_", "-")}="{value}"' for key, value in attrs.items())
    return f'<div class="cf-turnstile" data-sitekey="{sitekey}"{extra}></div>'


def render_call(target="'#ts-box'", params="sitekey: '0x4AAAAAAA_signin_sitekey', action: 'signin', cData: 'user-42', "
                              "'response-field-name': 'cf_token'"):
    """生成脚本显式渲染 Turnstile 的调用，参数是对象字面量。"""
    return f'<script>turnstile.render({target}, {{{params}}});</script>'


# 渲染目标在签到表单内；页面没有 .cf-turnstile 容器。
_EXPLICIT_PAGE = (_LOGIN + '<form id="frmSignin" action="attendance.php" method="post">'
                  '<input type="hidden" name="csrf_token" value="abc"><div id="ts-box"></div>{script}'
                  '<input type="submit" value="签到"></form>')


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


# 显式渲染型样本：字面量写法、引号、注释包装、驼峰键、responseField 对象各不相同，取值结果一致。
_EXPLICIT_SAMPLES = [
    pytest.param(render_call(), dict(sitekey=_SITEKEY, action="signin", cdata="user-42", response_field="cf_token"),
                 id="single-quoted-literal"),
    pytest.param('<script type="text/javascript">\n<!--\nturnstile.render(document.getElementById("ts-box"), '
                 '{"sitekey": "' + _SITEKEY + '", "action": "signin", "cData": "user-42", "responseField": {"name": "cf_token"}});\n//-->\n</script>',
                 dict(sitekey=_SITEKEY, action="signin", cdata="user-42", response_field="cf_token"),
                 id="comment-wrapped-element-target-camel-case-nested-response-field"),
    pytest.param('<script>var ready = true; if (ready) {\n  turnstile.renderExplicit("#ts-box", {\n'
                 '    sitekey: "' + _SITEKEY + '",\n    "action": "signin",\n    cData: "user-42",\n'
                 '    "response-field-name": "cf_token",\n    theme: "dark",\n  });\n}</script>',
                 dict(sitekey=_SITEKEY, action="signin", cdata="user-42", response_field="cf_token"),
                 id="multiline-render-explicit-with-extra-options"),
    pytest.param(render_call(params='"sitekey": "' + _SITEKEY + '", callback: function (t) { console.log(t); }'),
                 dict(sitekey=_SITEKEY, action="", cdata="", response_field=TURNSTILE_DEFAULT_RESPONSE_FIELD),
                 id="function-valued-option-ignored-and-optional-keys-default"),
]


@pytest.mark.parametrize("script,expected", _EXPLICIT_SAMPLES)
def test_explicit_render_in_signin_form_is_described(script, expected):
    """页面无容器但脚本以字面量渲染 Turnstile：sitekey / action / cdata / 字段名从渲染调用取，表单是渲染目标所在表单。"""
    detection = detect_turnstile_shape(_LOGIN + _EXPLICIT_PAGE.format(script=script), _PAGE)
    assert detection.code == "" and detection.reason == ""
    assert detection.form == TurnstileForm(form_action=_SIGNIN_FORM, hidden_inputs={"csrf_token": "abc"}, **expected)
    # 既有入口与检测结果一致：能描述出表单就返回它。
    assert find_turnstile_form(_LOGIN + _EXPLICIT_PAGE.format(script=script), _PAGE) == detection.form


def test_explicit_render_response_field_falls_back_to_hidden_input_then_default():
    """渲染型未声明字段名时沿用同一规则：表单内含 turnstile 的隐藏字段优先，再缺省组件缺省名。"""
    with_hidden = _LOGIN + _EXPLICIT_PAGE.format(script=render_call(params="sitekey: '0x4AAAAAAA_signin_sitekey'")).replace(
        "<input type=\"submit\"", '<input type="hidden" name="turnstile_response" value=""><input type="submit"')
    detection = detect_turnstile_shape(with_hidden, _PAGE)
    assert detection.form.response_field == "turnstile_response"
    assert detection.form.hidden_inputs == {"csrf_token": "abc", "turnstile_response": ""}
    bare = detect_turnstile_shape(_LOGIN + _EXPLICIT_PAGE.format(script=render_call(params="sitekey: '0x4AAAAAAA_signin_sitekey'")), _PAGE)
    assert bare.form.response_field == TURNSTILE_DEFAULT_RESPONSE_FIELD


def test_explicit_render_target_outside_form_falls_back_to_signin_form_rule():
    """渲染目标不在任何表单内时退回「含签到关键字的 form」规则；没有关键字时排除登录框取剩余表单。"""
    by_keyword = (_LOGIN + '<form action="takelogin.php"><input type="password"></form>'
                  + '<div id="ts-box"></div>' + render_call()
                  + '<form id="attendance" action="attendance.php"><input type="hidden" name="csrf_token" value="abc"></form>'
                  + '<form action="other.php"></form>')
    form = detect_turnstile_shape(by_keyword, _PAGE).form
    assert form.form_action == _SIGNIN_FORM and form.sitekey == _SITEKEY and form.hidden_inputs == {"csrf_token": "abc"}
    by_exclusion = (_LOGIN + '<div id="ts-box"></div>' + render_call()
                    + '<form action="takelogin.php"><input type="password"></form>'
                    + '<form action="signin.php"><input type="hidden" name="t" value="1"></form>')
    form = detect_turnstile_shape(by_exclusion, _PAGE).form
    assert form.form_action == "https://pt.example/signin.php" and form.hidden_inputs == {"t": "1"}


# 有 Turnstile 但形态不支持：都报「该站形态暂不支持」，code 形如 unsupported_shape，且 find_turnstile_form 仍为 None。
_UNSUPPORTED_SAMPLES = [
    pytest.param(_LOGIN + _EXPLICIT_PAGE.format(script=render_call(params="action: 'signin', cData: 'user-42'")),
                 "取不到 sitekey", id="render-literal-without-sitekey"),
    pytest.param(_LOGIN + _EXPLICIT_PAGE.format(script=render_call(params="sitekey: SITE_KEY, action: 'signin'")),
                 "取不到 sitekey", id="render-sitekey-from-variable"),
    pytest.param(_LOGIN + _EXPLICIT_PAGE.format(script=render_call(params="sitekey: getSiteKey(), action: 'signin'")),
                 "取不到 sitekey", id="render-sitekey-from-function-call"),
    pytest.param(_LOGIN + _EXPLICIT_PAGE.format(script=render_call(params="sitekey: SITE_KEY + '-v2'")),
                 "取不到 sitekey", id="render-sitekey-from-concatenation"),
    pytest.param(_LOGIN + _EXPLICIT_PAGE.format(script=render_call(params="opts")),
                 "参数不是可解析", id="render-params-not-an-object-literal"),
    pytest.param(_LOGIN + _EXPLICIT_PAGE.format(script='<script>turnstile.render("#ts-box");</script>'),
                 "参数不是可解析", id="render-without-params"),
    pytest.param(_LOGIN + _EXPLICIT_PAGE.format(script='<script>turnstile.render(</script>'),
                 "参数不是可解析", id="render-call-is-not-parseable"),
    pytest.param(_LOGIN + '<a href="logout.php">退出</a><div id="ts-box"></div>' + render_call()
                 + '<form action="takelogin.php"><input type="password"></form>',
                 "未定位到签到表单", id="render-target-and-no-signin-form"),
    pytest.param(_LOGIN + render_call(target="'#nowhere'"), "未定位到签到表单",
                 id="render-target-not-found-and-no-form"),
    pytest.param(_LOGIN + '<form action="attendance.php">' + container(response_field="false") + "</form>",
                 "未生成隐藏字段", id="container-response-field-false"),
    pytest.param(_LOGIN + _EXPLICIT_PAGE.format(script=render_call(
        params="sitekey: '0x4AAAAAAA_signin_sitekey', 'response-field': 'false'")),
        "未生成隐藏字段", id="render-response-field-false"),
]


@pytest.mark.parametrize("page,reason_hint", _UNSUPPORTED_SAMPLES)
def test_unsupported_shapes_report_reason_and_no_form(page, reason_hint):
    """有 Turnstile 但形态不支持：form 为空、code 为 unsupported_shape、原因指明哪一步不支持；不会被当成「无 Turnstile」。"""
    detection = detect_turnstile_shape(page, _PAGE)
    assert isinstance(detection, TurnstileDetection)
    assert detection.form is None
    assert detection.code == "unsupported_shape"
    assert "该站形态暂不支持" in detection.reason and reason_hint.lower() in detection.reason.lower()
    assert find_turnstile_form(page, _PAGE) is None


# 门控型样本：sitekey 由站点脚本先向接口取值再渲染，页面里根本没有可取的字面量。
_GATE_SAMPLES = [
    pytest.param('<div id="turnstile_gate"></div><script>$.get("ajax_turnstile.php", function (k) { '
                 'turnstile.render("#turnstile_gate", {sitekey: k.sitekey}); });</script>'
                 + '<form action="attendance.php"><input type="submit" value="签到"></form>',
                 id="hdwing-gate-then-render-with-variable-sitekey"),
    pytest.param('<script>fetch("/api/turnstile/sitekey").then(function (r) { return r.json(); }).then(function (d) { '
                 'turnstile.render("#ts-box", {sitekey: d.sitekey}); });</script>'
                 + '<form action="attendance.php"><div id="ts-box"></div></form>',
                 id="fetch-sitekey-endpoint-then-render"),
    pytest.param('<script>var xhr = new XMLHttpRequest(); xhr.open("GET", "/gate/captcha.php"); '
                 'xhr.onload = function () { turnstile.render("#ts-box", {sitekey: JSON.parse(xhr.responseText).sitekey}); };'
                 '</script><form action="attendance.php"><div id="ts-box"></div></form>',
                 id="xhr-captcha-endpoint-then-render"),
    pytest.param('<script src="https://challenges.cloudflare.com/turnstile/v0/api.js" async defer></script>'
                 '<form action="attendance.php"><div id="ts-box"></div></form>'
                 '<script>$.ajax({url: "ajax_turnstile.php", success: function (r) { $("#ts-box").html(r.html); '
                 'turnstile.render("#ts-box", {sitekey: r.sitekey, action: "signin"}); }});</script>',
                 id="ajax-delivers-sitekey-and-renders-into-form"),
]


@pytest.mark.parametrize("page", _GATE_SAMPLES)
def test_gate_shape_is_unsupported_and_names_dynamic_sitekey(page):
    """门控型：脚本先拉取 sitekey 再渲染 → 直接报不支持「sitekey 由站点脚本动态下发」，不尝试解析。"""
    detection = detect_turnstile_shape(page, _PAGE)
    assert detection.form is None and detection.code == "unsupported_shape"
    assert "该站形态暂不支持：sitekey 由站点脚本动态下发" in detection.reason
    assert find_turnstile_form(page, _PAGE) is None


def test_gate_marker_alone_does_not_hide_a_complete_container():
    """页面既有完整容器又有门控型的 ajax 调用时，容器型优先，不被门控特征误伤。"""
    page = (_LOGIN + '<form action="attendance.php">' + container() + '</form>'
            '<script>$.get("ajax_turnstile.php", function (r) { turnstile.render("#login-ts", {sitekey: r.sitekey}); });</script>')
    detection = detect_turnstile_shape(page, _PAGE)
    assert detection.code == "" and detection.form.sitekey == _SITEKEY


def test_complete_container_wins_over_render_call_with_variable_sitekey():
    """签到表单内已有完整容器时优先用容器，不受页面别处的渲染调用干扰（多容器 / 登录框干扰同理）。"""
    page = (_LOGIN + '<form action="attendance.php">' + container(action="signin") + "</form>"
            + '<form action="takelogin.php"><input type="password"><div id="ts-box"></div>'
            + render_call(params="sitekey: LOGIN_KEY") + "</form>")
    detection = detect_turnstile_shape(page, _PAGE)
    assert detection.code == "" and detection.form.sitekey == _SITEKEY and detection.form.action == "signin"


@pytest.mark.parametrize("page", [
    _LOGIN + "<span>今日已签到</span>",
    _LOGIN + '<form action="attendance.php"><input type="submit" value="签到"></form>',
    _LOGIN + container(),
    _LOGIN + '<form action="attendance.php"><div class="cf-turnstile"></div></form>',
    _LOGIN + '<form action="attendance.php"><div class="cf-turnstile" data-sitekey=""></div></form>',
    # 只引用 api.js、没有任何渲染调用：没有 Turnstile 可解，流程照旧。
    _LOGIN + '<form action="attendance.php"><script src="https://challenges.cloudflare.com/turnstile/v0/api.js" async defer></script>'
             '<input type="submit" value="签到"></form>',
    # 与 sitekey / gate / captcha 无关的异步请求，也不是 Turnstile。
    _LOGIN + '<form action="attendance.php"><script>fetch("/api/userinfo.php").then(function () {});</script>'
             '<input type="submit" value="签到"></form>',
    # 页面里有 turnstile 字样但没有渲染调用也没有容器（例如只是说明文字）。
    _LOGIN + '<form action="attendance.php"><p>本站启用了 turnstile 人机验证</p><input type="submit" value="签到"></form>',
    "",
])
def test_pages_without_turnstile_return_none(page):
    """没有 Turnstile、或容器无 sitekey且无渲染调用时返回 None，流程回到原逻辑。"""
    assert detect_turnstile_shape(page, _PAGE) is None
    assert find_turnstile_form(page, _PAGE) is None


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


def test_coded_failure_message_is_classified_as_solve_service_error():
    """带 code 的失败文案归入通知的「解盾服务异常」类别，不被误归为登录失效，也不被丢弃。"""
    from app.plugins.autosignin.notification import build_notification_content
    from app.plugins.autosignin.result import SiteResult, merge_failure_messages

    message = "签到失败，Turnstile 解盾服务繁忙，请稍后重试"
    assert merge_failure_messages(message) == "Turnstile 解盾服务繁忙，请稍后重试"
    content = build_notification_content("2026-12-01", "签到",
                                         [SiteResult("测试站", message, False, False, "queue_full")],
                                         1, [1], [1])
    assert [block.title for block in content.blocks] == ["登录或访问失败 · 1"]
    # 站点 1 在本次重试列表里，分组行带 ↻ 标记。
    assert content.blocks[0].text == "解盾服务异常：测试站 ↻"


def test_explicit_render_prefers_signin_widget_over_login_widget():
    """页面先用脚本渲染登录框的 Turnstile 再渲染签到框的：取签到表单内目标的那次调用。"""
    page = (_LOGIN + '<form action="takelogin.php"><input type="password"><div id="login-ts"></div></form>'
            + render_call(target="'#login-ts'", params="sitekey: '0x4AAAAAAA_login_sitekey'")
            + '<form action="attendance.php"><div id="ts-box"></div></form>'
            + render_call(target="'#ts-box'", params=f"sitekey: '{_SITEKEY}', action: 'signin'"))
    detection = detect_turnstile_shape(page, _PAGE)
    assert detection.code == ""
    assert detection.form.sitekey == _SITEKEY and detection.form.action == "signin"
    assert detection.form.form_action == _SIGNIN_FORM


def test_explicit_render_skips_unparseable_call_when_another_is_complete():
    """一处渲染的 sitekey 是变量、另一处是完整字面量时，按完整的那处走，不因前者报不支持。"""
    page = (_LOGIN + '<form action="other.php"><div id="other-ts"></div></form>'
            + render_call(target="'#other-ts'", params="sitekey: OTHER_KEY")
            + _EXPLICIT_PAGE.format(script=render_call(target="'#ts-box'")))
    detection = detect_turnstile_shape(page, _PAGE)
    assert detection.code == "" and detection.form.sitekey == _SITEKEY
    assert detection.form.form_action == _SIGNIN_FORM


# 解盾服务错误码到用户文案：每个码都有专属文案，不落「Turnstile 解盾失败」兜底；
# 配置类指向宿主 cfsolve 配置，不可达类写明服务不可达；全部文案不含账号 / 令牌 / 状态码字样。
_REASON_CASES = [
    ("not_configured", "请检查宿主 cfsolve 配置"),
    ("unknown_profile", "请检查宿主 cfsolve 配置"),
    ("identity_unavailable", "请检查宿主 cfsolve 配置"),
    ("unauthorized", "请检查宿主 cfsolve"),
    ("proxy_required", "请检查宿主 cfsolve"),
    ("invalid_proxy", "请检查宿主 cfsolve"),
    ("service_unreachable", "解盾服务不可达"),
    ("proxy_mismatch", "代理"),
    ("identity_mismatch", "身份"),
    ("empty_token", "未返回有效结果"),
    ("confirm_failed", "未确认"),
    ("queue_full", "繁忙"),
    ("queue_timeout", "繁忙"),
    ("shutting_down", "繁忙"),
    ("unsupported_challenge", "不支持该站构建"),
    ("unsupported_shape", "该站 Turnstile 形态暂不支持"),
    ("challenge_page_not_cleared", "Cloudflare 挑战"),
    ("invalid_request", "请求构造错误"),
    ("payload_too_large", "版本不匹配"),
    ("not_found", "版本不匹配"),
    ("method_not_allowed", "版本不匹配"),
    ("solve_timeout", "请稍后重试"),
    ("upstream_unreachable", "请稍后重试"),
    ("cloudflare_rejected", "请稍后重试"),
    ("internal_error", "请稍后重试"),
    ("invalid_response", "请稍后重试"),
    # Turnstile 分支自己的探测 / 提交被站点拒绝；文案按 ADR 0002 D6，不带状态码。
    ("probe_http_error", "探测请求被站点拒绝"),
    ("submit_challenged", "签到提交被 Cloudflare 挑战"),
    ("submit_http_error", "签到提交被站点拒绝"),
]


@pytest.mark.parametrize("code,hint", _REASON_CASES)
def test_solve_failure_reason_is_specific_per_code(code, hint):
    """每个已知错误码都有专属文案并命中关键词，不落兜底。"""
    from app.plugins.autosignin import AutoSignIn

    reason = AutoSignIn._AutoSignIn__turnstile_reason(code)
    assert hint in reason, reason
    assert reason != "Turnstile 解盾失败"
    assert reason.startswith(("Turnstile", "该站", "签到页", "签到提交"))


@pytest.mark.parametrize("code,hint", _REASON_CASES)
def test_solve_failure_reason_hides_credentials_and_status_words(code, hint):
    """文案不含 unauthorized / token / 429 字样与错误码原文。"""
    from app.plugins.autosignin import AutoSignIn

    reason = AutoSignIn._AutoSignIn__turnstile_reason(code)
    lowered = reason.lower()
    assert "unauthorized" not in lowered and "429" not in lowered
    assert code not in reason
    assert "token" not in lowered


def test_solve_failure_reason_exhausted_retry_is_distinct_from_single_failure():
    """重发用尽后的文案与单次失败区分开，用户能看出已经重试过。"""
    from app.plugins.autosignin import AutoSignIn

    assert AutoSignIn._AutoSignIn__turnstile_reason("queue_full", exhausted=True) != AutoSignIn._AutoSignIn__turnstile_reason("queue_full")
    assert "重试" in AutoSignIn._AutoSignIn__turnstile_reason("queue_full", exhausted=True)


def test_unknown_solve_failure_code_falls_back_to_generic_reason():
    """契约外的新错误码仍有兜底文案，不会把服务端原文或空串直接给用户。"""
    from app.plugins.autosignin import AutoSignIn

    assert AutoSignIn._AutoSignIn__turnstile_reason("brand_new_code") == "Turnstile 解盾失败"
    assert AutoSignIn._AutoSignIn__turnstile_reason("") == "Turnstile 解盾失败"
