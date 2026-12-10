"""签到结果及页面证据校验，禁止用登录状态或缺失按钮推断签到完成。"""

import re
from typing import Any, Dict, List, NamedTuple, Optional, Tuple
from urllib.parse import urljoin, urlsplit

from app.adapters.network.cloudflare import under_challenge
from app.sdk.network import SiteUtils
from lxml import etree

# 宿主只认三个挑战页标题，这里补充常见的挑战与拦截页标题片段。
CHALLENGE_TITLE_HINTS = (
    'just a moment', 'attention required', 'checking your browser',
    'verifying you are human', 'one more step', 'ddos-guard',
    '请稍候', '人机验证', '安全验证',
)
# 挑战页与拦截页的正文特征；不用单独的 challenge-platform，正常页面也会注入 jsd 脚本。
CHALLENGE_BODY_MARKERS = (
    'cf_chl_opt', 'challenge-platform/h/', 'orchestrate/chl_page', 'cf-browser-verification',
    'cf-error-details', 'attention required! | cloudflare',
    'verifying you are human', 'enable javascript and cookies to continue',
    'checking your browser before accessing',
)


# cfsolve 服务声明 retryable=true 的错误码（契约 §10）：原样重发有可能成功。
# 宿主门面在服务不可达、响应非 JSON 时本地生成的可重试码同样属于瞬时类。
# 其余码（配置错误、未配置、能力边界、需要改配置才能通过）一律视为持久类，不进重试；
# 老宿主门面分不清未配置与不可达时的 identity_unavailable，插件本地核对不过的 proxy_mismatch / identity_mismatch，
# 以及 Turnstile 分支自己的探测 / 提交被站点拒绝（probe_http_error / submit_http_error / submit_challenged）与回读未确认
# （confirm_failed），都归持久类：重发同样的请求不会得到别的结果。
TRANSIENT_CODES = frozenset({
    "queue_full", "queue_timeout", "internal_error", "upstream_unreachable",
    "cloudflare_rejected", "shutting_down", "solve_timeout",
    "service_unreachable", "invalid_response",
})

# 站点处理器自带的失败码（不是解盾服务码）：同样只用于跳过登录回退与重试，
# 但不参与「解盾服务异常」归类，通知里仍按文案细分。
SITE_FAILURE_CODES = frozenset({
    # 猪猪页面闲置锁定（HTTP 423）：要用户手动过二次验证才能解锁。
    "idle_locked",
})


class SiteResult(NamedTuple):
    """分别保留请求动作的完成状态与登录证据，登录保号不能冒充签到。"""

    site_name: str
    message: str
    success: bool
    logged_in: bool = False
    # 失败码：解盾服务码（TRANSIENT_CODES）或站点自带码（SITE_FAILURE_CODES）。非空表示不要再做登录回退，
    # 并参与重试与通知分类。
    code: str = ""

    @property
    def completed(self) -> bool:
        """已签到或确认登录均完成本轮访问任务，签到 API 仍单独使用 success。"""
        return self.success or self.logged_in


class TurnstileForm(NamedTuple):
    """签到表单内 Turnstile 的表单描述：容器型取容器属性，脚本显式渲染型取渲染调用的字面量。"""

    # 表单提交地址，按页面地址补全为绝对地址。
    form_action: str
    # sitekey，调用解盾服务时必须显式传入。
    sitekey: str
    # Turnstile action，未声明为空串。
    action: str
    # Turnstile cData，未声明为空串。
    cdata: str
    # 提交表单时放 token 的字段名。
    response_field: str
    # 表单内已有的隐藏字段，提交时原样带上。
    hidden_inputs: Dict[str, str]


class TurnstileDetection(NamedTuple):
    """
    页面 Turnstile 的检测结果：form 非空表示形态受支持且已描述出签到表单；
    form 为空且 code 非空表示有 Turnstile 但该站形态不支持，reason 是给用户看的原因。
    """

    form: Optional[TurnstileForm]
    # 不支持形态的错误码，形如 unsupported_shape；支持时为空串。
    code: str = ""
    # 不支持的原因（用户可见文案片段）；支持时为空串。
    reason: str = ""


# Cloudflare Turnstile 组件缺省生成的响应字段名。
TURNSTILE_DEFAULT_RESPONSE_FIELD = "cf-turnstile-response"
# 有 Turnstile 但该站形态不支持的错误码：持久类，不进重试也不做登录回退。
TURNSTILE_UNSUPPORTED_CODE = "unsupported_shape"
_UNSUPPORTED_PREFIX = "该站形态暂不支持："
_HIDDEN_INPUT_DISABLED_REASON = "Turnstile 未生成隐藏字段"
_DYNAMIC_SITEKEY_REASON = "sitekey 由站点脚本动态下发"

# 容器型：签到 form 内带 data-sitekey 的 .cf-turnstile。
_TURNSTILE_WIDGET_XPATH = ".//*[contains(concat(' ', normalize-space(@class), ' '), ' cf-turnstile ')]"
_PASSWORD_INPUT_XPATH = ".//input[translate(@type, 'PASSWORD', 'password')='password']"
_HIDDEN_TURNSTILE_INPUT_XPATH = (".//input[@type='hidden' and "
                                 "contains(translate(@name, 'TURNSTILE', 'turnstile'), 'turnstile')]/@name")

# 站点自建 gate：脚本先向含 sitekey / gate / captcha / turnstile 的接口取值，再渲染 Turnstile。
# 只认页面脚本里的请求调用与其 URL 字面量，不碰 <script src> 与普通链接。
_GATE_REQUEST = re.compile(
    r"(?:\bfetch\s*\(\s*|\$\.(?:get|post|getJSON)\s*\(\s*|\$\.ajax\s*\(\s*\{\s*url\s*:\s*"
    r"|\b(?:axios|request)(?:\.(?:get|post))?\s*\(\s*|\b\w+\s*\.\s*open\s*\(\s*['\"](?:GET|POST)['\"]\s*,\s*)"
    r"(?P<quote>['\"`])(?P<url>[^'\"`]*(?:sitekey|site-key|gate|captcha|turnstile)[^'\"`]*)(?P=quote)",
    re.IGNORECASE | re.DOTALL,
)
# 显式渲染调用入口：turnstile.render( / turnstile.renderExplicit(；参数由 _split_call_args 按括号深度切分。
_RENDER_CALL_HEAD = re.compile(r"\bturnstile\s*\.\s*render(?:Explicit)?\s*\(", re.IGNORECASE)
_JS_STRING = r"(?:'(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\"|`(?:[^`\\]|\\.)*`)"
_JS_STRING_RE = re.compile(_JS_STRING, re.DOTALL)
# 顶层键：带引号的键或裸标识符。
_RENDER_KEY_RE = re.compile(r"(?:(?P<q>['\"])(?P<quoted>[^'\"]+)(?P=q)|(?P<bare>[A-Za-z_$][\w$]*))\s*:\s*", re.DOTALL)
_RENDER_TARGET_BY_ID_RE = re.compile(
    r"document\s*\.\s*(?:getElementById|querySelector)\s*\(\s*(['\"])(?P<id>[^'\"]+)\1\s*\)\s*$", re.DOTALL)


def _unquote_js_string(raw: str) -> str:
    """去掉 JS 字符串字面量的引号，并还原常见转义。"""
    body = raw[1:-1]
    return re.sub(r"\\(['\"`\\])", r"\1", body)


def _parse_render_params(literal: Optional[str]) -> Optional[Dict[str, str]]:
    """
    解析 turnstile.render 的对象字面量，返回顶层键到字符串值的映射。

    只取字符串字面量与 true / false；嵌套对象、数组、函数与变量取不到值时记为空串（键仍存在）。
    参数不是对象字面量（变量、函数调用、拼接）或解析失败时返回 None。
    """
    text = (literal or "").strip()
    if not (text.startswith("{") and text.endswith("}")):
        return None
    body = text[1:-1]
    values: Dict[str, str] = {}
    index, length = 0, len(body)
    while index < length:
        while index < length and body[index] in " \t\r\n,":
            index += 1
        if index >= length:
            break
        key_match = _RENDER_KEY_RE.match(body, index)
        if not key_match:
            return None
        key = key_match.group("quoted") if key_match.group("quoted") is not None else key_match.group("bare")
        index = key_match.end()
        string_match = _JS_STRING_RE.match(body, index)
        if string_match:
            values[key] = _unquote_js_string(string_match.group(0))
            index = string_match.end()
        elif re.match(r"true\b", body[index:], re.IGNORECASE):
            values[key], index = "true", index + 4
        elif re.match(r"false\b", body[index:], re.IGNORECASE):
            values[key], index = "false", index + 5
        elif index < length and body[index] in "{[":
            # 嵌套对象 / 数组：顶层键保留，值取不到；嵌套对象里的字符串子键以「键.子键」暴露（如 responseField.name）。
            nested_end = _skip_nested(body, index, "{[", "}]")
            nested = _parse_render_params(body[index:nested_end]) if body[index] == "{" else None
            values[key] = ""
            for sub_key, sub_value in (nested or {}).items():
                if sub_value:
                    values[f"{key}.{sub_key}"] = sub_value
            index = nested_end
        elif index < length and (body[index] == "(" or re.match(r"function\b", body[index:], re.IGNORECASE)
                                 or re.match(r"[A-Za-z_$][\w$]*\s*=>", body[index:])):
            # 函数值：跳到函数体或括号结束，值取不到。
            values[key], index = "", _skip_function(body, index)
        else:
            # 变量、函数调用、拼接等：取不到字面量，但解析继续，由调用方按缺键处理。
            end = re.search(r"[,}]", body[index:])
            values[key], index = "", index + (end.start() if end else len(body) - index)
        if index < length and body[index] not in ",}":
            return None
    return values


def _skip_nested(body: str, index: int, opens: str, closes: str) -> int:
    """跳过从 index 开始的嵌套对象 / 数组 / 括号组，返回结束位置。"""
    depth = 0
    while index < len(body):
        char = body[index]
        string_match = _JS_STRING_RE.match(body, index) if char in "'\"`" else None
        if string_match:
            index = string_match.end()
            continue
        if char in opens:
            depth += 1
        elif char in closes:
            depth -= 1
            if depth == 0:
                return index + 1
        index += 1
    return index


def _skip_function(body: str, index: int) -> int:
    """跳过函数表达式（function (...) {...}、箭头函数、或以左括号开头的立即调用），值取不到；返回结束位置。"""
    keyword = re.match(r"function\b\s*(?:[A-Za-z_$][\w$]*)?\s*", body[index:], re.IGNORECASE)
    if keyword:
        index += keyword.end()
    elif body[index] == "(":
        pass
    else:
        # 箭头函数的参数可能是单个标识符：t => ...
        single = re.match(r"[A-Za-z_$][\w$]*\s*", body[index:])
        if not single:
            return index
        index += single.end()
    if index < len(body) and body[index] == "(":
        index = _skip_nested(body, index, "(", ")")
    arrow = re.match(r"\s*=>\s*", body[index:])
    if arrow:
        index += arrow.end()
    index += len(body[index:]) - len(body[index:].lstrip())
    if index < len(body) and body[index] == "{":
        return _skip_nested(body, index, "{", "}")
    if index < len(body) and body[index] == "(":
        return _skip_nested(body, index, "(", ")")
    # 表达式体（如 t => t.id）：到顶层逗号或结尾。
    end = re.search(r"[,}]", body[index:])
    return index + (end.start() if end else len(body) - index)


def _split_call_args(source: str, open_index: int) -> Optional[List[str]]:
    """
    按括号深度切分一次 JS 调用的顶层参数，open_index 指向左括号；字符串与注释不参与计数。

    只在圆括号深度为 1 且不在花括号 / 方括号内时按逗号切分，所以对象字面量里的逗号不会被拆开。
    返回各参数原文列表（已 strip）；括号不配对或注释未闭合时返回 None。
    """
    args, buffer = [], []
    depth, braces, index, length = 1, 0, open_index + 1, len(source)
    while index < length:
        char = source[index]
        string_match = _JS_STRING_RE.match(source, index) if char in "'\"`" else None
        if string_match:
            buffer.append(string_match.group(0))
            index = string_match.end()
            continue
        if source.startswith("//", index):
            # 旧式页面用 <!-- ... //--> 包裹脚本，行注释只认到行尾。
            end = source.find("\n", index)
            if end == -1:
                break
            index = end
            continue
        if source.startswith("/*", index):
            end = source.find("*/", index + 2)
            if end == -1:
                return None
            index = end + 2
            continue
        if char in "{[":
            braces += 1
        elif char in "}]":
            braces -= 1
            if braces < 0:
                return None
        elif char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                args.append("".join(buffer).strip())
                return args if braces == 0 else None
        elif char == "," and depth == 1 and braces == 0:
            args.append("".join(buffer).strip())
            buffer = []
            index += 1
            continue
        buffer.append(char)
        index += 1
    return None


def _render_calls(scripts: str) -> List[Tuple[str, Optional[Dict[str, str]]]]:
    """
    取页面脚本里全部显式渲染调用：(渲染目标原文, 解析出的参数或 None)。

    调用本身括号不配对（页面脚本被截断或写坏）时记为 ("", None)，由调用方报参数不可解析。
    """
    calls: List[Tuple[str, Optional[Dict[str, str]]]] = []
    for head in _RENDER_CALL_HEAD.finditer(scripts or ""):
        args = _split_call_args(scripts, head.end() - 1)
        if args is None:
            calls.append(("", None))
            continue
        params = args[1] if len(args) > 1 else ""
        calls.append((args[0], _parse_render_params(params)))
    return calls


def _render_target_id(target: str) -> Optional[str]:
    """把渲染目标规整为元素 id：支持 '#id'、'id' 字符串与 document.getElementById('id')。"""
    target = (target or "").strip()
    by_id = _RENDER_TARGET_BY_ID_RE.match(target)
    if by_id:
        target = by_id.group("id")
    else:
        string_match = _JS_STRING_RE.match(target)
        if not string_match or string_match.end() != len(target):
            return None
        target = _unquote_js_string(string_match.group(0))
    target = target.strip()
    if target.startswith("#"):
        target = target[1:]
    return target or None


def _pick_signin_form(candidates: List[Any], allow_login_fallback: bool = True) -> Optional[Any]:
    """
    多个候选表单时优先 action 或 id 含 attendance 的签到表单，其次排除带密码框的登录表单，最后取第一个。

    容器型沿用既有行为（只剩登录框也可取它）；显式渲染型没有表单内容器可依赖，只剩登录框时视为未定位到。
    """
    if not candidates:
        return None
    signin = [form for form in candidates
              if "attendance" in f"{form.get('action') or ''} {form.get('id') or ''}".lower()]
    if signin:
        return signin[0]
    non_login = [form for form in candidates if not form.xpath(_PASSWORD_INPUT_XPATH)]
    if non_login:
        return non_login[0]
    return candidates[0] if allow_login_fallback else None


def _response_field_of(declared: str, form) -> str:
    """响应字段名三级回退：data-response-field-name → 表单内名字含 turnstile 的隐藏字段 → 组件缺省名。"""
    declared = (declared or "").strip()
    if not declared:
        named = form.xpath(_HIDDEN_TURNSTILE_INPUT_XPATH)
        declared = (named[0] or "").strip() if named else ""
    return declared or TURNSTILE_DEFAULT_RESPONSE_FIELD


def _turnstile_form(form, page_url: Optional[str], sitekey: str, action: str, cdata: str,
                    response_field: str) -> TurnstileForm:
    """按容器属性或渲染参数组装表单描述，表单地址按页面地址补全，隐藏字段原样带上。"""
    action_url = form.get("action") or ""
    hidden_inputs = {node.get("name"): node.get("value") or ""
                     for node in form.xpath(".//input[@type='hidden' and @name]")}
    return TurnstileForm(
        form_action=urljoin(page_url, action_url) if page_url else action_url,
        sitekey=sitekey,
        action=action,
        cdata=cdata,
        response_field=response_field,
        hidden_inputs=hidden_inputs,
    )


def _unsupported(reason: str) -> TurnstileDetection:
    """有 Turnstile 但形态不支持：code 固定，文案以「该站形态暂不支持：」开头。"""
    return TurnstileDetection(None, TURNSTILE_UNSUPPORTED_CODE, _UNSUPPORTED_PREFIX + reason)


def detect_turnstile_shape(source: str, page_url: Optional[str] = None) -> Optional[TurnstileDetection]:
    """
    识别页面里的 Turnstile 形态；没有 Turnstile 时返回 None，流程照旧。

    - 容器型（支持）：签到 form 内带 data-sitekey 的 .cf-turnstile 容器，优先级最高，页面别处的脚本不参与。
      容器 data-response-field="false"（站点关掉了生成 hidden input）→ 不支持。
    - 站点自建 gate 型（不支持）：脚本先向含 sitekey / gate / captcha / turnstile 的接口取值再渲染，
      sitekey 不是页面里的字面量 → 直接报不支持，不浪费一次解盾。
    - 脚本显式渲染型（支持）：页面无可用容器，但有 turnstile.render(target, {...}) / renderExplicit 调用，
      sitekey / action / cData / response-field-name 从对象字面量取；表单取渲染目标所在 form，
      目标不在 form 内时退回「含签到关键字的 form」规则。缺 sitekey 或参数不是可解析的字面量 → 不支持。
    """
    if not source:
        return None
    document = etree.HTML(source)
    if document is None:
        return None
    widgets = [widget for widget in document.xpath(_TURNSTILE_WIDGET_XPATH)
               if (widget.get("data-sitekey") or "").strip() and widget.xpath("ancestor::form[1]")]
    if widgets:
        # 与容器型既有规则一致：先选签到表单（attendance 关键字优先，再排除登录框），再取其内第一个带 sitekey 的容器。
        form = _pick_signin_form(list(dict.fromkeys(widget.xpath("ancestor::form[1]")[0] for widget in widgets)))
        widget = next(widget for widget in widgets if widget.xpath("ancestor::form[1]")[0] == form)
        if (widget.get("data-response-field") or "").strip().lower() == "false":
            return _unsupported(_HIDDEN_INPUT_DISABLED_REASON)
        return TurnstileDetection(_turnstile_form(
            form, page_url,
            (widget.get("data-sitekey") or "").strip(),
            (widget.get("data-action") or "").strip(),
            (widget.get("data-cdata") or "").strip(),
            _response_field_of(widget.get("data-response-field-name"), form),
        ))
    scripts = "\n".join(document.xpath("//script[not(@src)]/text()"))
    if _GATE_REQUEST.search(scripts):
        return _unsupported(_DYNAMIC_SITEKEY_REASON)
    calls = _render_calls(scripts)
    if not calls:
        return None
    # 先把每个渲染调用落成候选表单（渲染目标所在 form，否则退回「含签到关键字的 form」规则），再按既有规则选签到表单，
    # 页面同时渲染登录框与签到框时才不会拿错；全部候选都取不到 sitekey / 不可解析时按第一个调用报不支持。
    forms = document.xpath("//form")
    fallback = _pick_signin_form(forms, allow_login_fallback=False)
    candidates: List[Tuple[Any, Dict[str, str]]] = []
    unsupported: Optional[str] = None
    for target, values in calls:
        if values is None:
            unsupported = unsupported or "turnstile.render 的参数不是可解析的对象字面量"
            continue
        if not (values.get("sitekey") or "").strip():
            unsupported = unsupported or "turnstile.render 的字面量里取不到 sitekey"
            continue
        target_id = _render_target_id(target)
        nodes = document.xpath("//*[@id=$id]", id=target_id) if target_id else []
        form = nodes[0].xpath("ancestor::form[1]") if nodes else []
        form = form or ([fallback] if fallback is not None else [])
        if not form:
            unsupported = unsupported or "未定位到签到表单"
            continue
        if (values.get("response-field") or "").strip().lower() == "false":
            return _unsupported(_HIDDEN_INPUT_DISABLED_REASON)
        candidates.append((form[0], values))
    if not candidates:
        return _unsupported(unsupported or "turnstile.render 的字面量里取不到 sitekey")
    form, values = next((form, values) for form, values in candidates
                        if form == _pick_signin_form([form for form, _ in candidates]))
    return TurnstileDetection(_turnstile_form(
        form, page_url,
        values["sitekey"].strip(),
        (values.get("action") or "").strip(),
        (values.get("cdata") or values.get("cData") or "").strip(),
        _response_field_of(values.get("response-field-name") or values.get("responseField.name"), form),
    ))


def find_turnstile_form(source: str, page_url: Optional[str] = None) -> Optional[TurnstileForm]:
    """
    定位签到表单内的 Turnstile（容器型或脚本显式渲染型），返回表单描述；没有或不支持的形态返回 None。

    需要区分「没有 Turnstile」与「有 Turnstile 但形态不支持」时用 detect_turnstile_shape。
    """
    detection = detect_turnstile_shape(source, page_url)
    return detection.form if detection else None


# 站点自建的「滑动认证」门控：拖动滑块到底后脚本只是 GET 一个写死的 set_access_token 地址换 cookie，
# 没有轨迹或图像校验；通过后重访签到页才是真正的 NexusPHP 签到页。
_SLIDE_GATE_TITLE = re.compile(r"<title[^>]*>\s*滑动认证\s*</title>", re.IGNORECASE)
_SLIDE_GATE_MARKER = 'id="dragContainer"'
# 门控脚本地址：文件名带两段哈希，每次下发门控页都可能变化，必须从页面现取。
_SLIDE_GATE_SCRIPT = re.compile(
    r"<script[^>]+src=[\"'](?P<src>[^\"']*?/slide_check_[A-Za-z0-9+=_-]+\.js)(?:\?[^\"']*)?[\"']", re.IGNORECASE)
# 脚本里写死的换 cookie 地址；cookie 名就是路径里 set_access_token- 之后的第一段。
_SLIDE_GATE_TOKEN_URL = re.compile(
    r"[\"'](?P<url>(?:https?://[^/\"']+)?/set_access_token-(?P<name>[A-Za-z0-9]+)-[A-Za-z0-9=_+/-]+)[\"']", re.IGNORECASE)


def detect_slide_gate(source: str) -> Optional[str]:
    """
    识别站点自建的「滑动认证」门控页，返回门控脚本地址（相对或绝对）；不是门控页时返回 None。

    只认标题、拖动容器与脚本地址三者同时出现的页面，避免把普通签到页误判成门控。
    """
    if not source or not _SLIDE_GATE_TITLE.search(source) or _SLIDE_GATE_MARKER not in source:
        return None
    script = _SLIDE_GATE_SCRIPT.search(source)
    return script.group("src") if script else None


def slide_gate_token_url(script_source: str, page_url: Optional[str] = None) -> Tuple[Optional[str], Optional[str]]:
    """
    从门控脚本里取出换 cookie 的地址与它将下发的 cookie 名。

    :param script_source: 门控脚本正文
    :param page_url: 门控页地址，脚本里是相对地址时据此补全
    :return: (换 cookie 的绝对地址, cookie 名)；脚本形态变化取不到时均为 None
    """
    match = _SLIDE_GATE_TOKEN_URL.search(script_source or "")
    if not match:
        return None, None
    token_url = match.group("url")
    if page_url and not urlsplit(token_url).scheme:
        token_url = urljoin(page_url, token_url)
    return token_url, match.group("name")

def proxy_host_of(proxy: str) -> Optional[str]:
    """与宿主 cfsolve._strip_credentials 同式：去掉代理串里的凭据，只留协议、主机与端口。"""
    scheme, separator, rest = (proxy or "").partition("://")
    if not separator:
        return proxy or ""
    _, _, host_port = rest.rpartition("@")
    return f"{scheme}://{host_port}"


def turnstile_failure_reason(code: str, exhausted: bool = False) -> str:
    """
    把解盾服务错误码映射为不含 unauthorized / token / 429 字样的用户文案；配置类指向宿主 cfsolve 配置。

    通用 Turnstile 分支与自带 Turnstile 的站点处理器共用这一份映射，避免同码不同文案。
    """
    if code in {"queue_full", "queue_timeout", "shutting_down"}:
        return "Turnstile 解盾服务繁忙" + ("，已重发一次仍未成功，请稍后重试" if exhausted else "，请稍后重试")
    # 配置类：未配置、profile 未知、凭据 / 代理配置不对，都要改宿主配置才能通过。
    if code == "not_configured":
        return "Turnstile 签到需要宿主配置 cfsolve，请检查宿主 cfsolve 配置"
    if code in {"unauthorized", "unknown_profile", "proxy_required", "invalid_proxy"}:
        return "Turnstile 解盾服务配置错误，请检查宿主 cfsolve 配置"
    # 老宿主门面只能拿到 identity()=None，分不清是未配置还是不可达，统一提示检查配置。
    if code == "identity_unavailable":
        return "Turnstile 解盾身份不可用，请检查宿主 cfsolve 配置"
    if code in {"service_unreachable", "invalid_response"}:
        return "Turnstile 解盾服务不可达，请稍后重试"
    # 插件本地核对失败：解盾成功但身份 / 出口与本次请求不一致，或服务没给出 token。
    if code == "identity_mismatch":
        return "Turnstile 解盾身份与本次请求不一致，已丢弃解盾结果，请检查宿主 cfsolve 配置"
    if code == "proxy_mismatch":
        return "Turnstile 解盾出口与本次请求的代理不一致，已丢弃解盾结果，请检查站点代理与宿主 cfsolve 配置"
    if code == "empty_token":
        return "Turnstile 解盾服务未返回有效结果，请稍后重试"
    if code == "confirm_failed":
        return "Turnstile 签到已提交但未确认到签到成功状态"
    # Turnstile 分支自己的请求被站点拒绝；状态码只进日志。
    if code == "probe_http_error":
        return "Turnstile 探测请求被站点拒绝，请稍后重试或打开站点浏览器仿真"
    if code == "submit_challenged":
        return "签到提交被 Cloudflare 挑战，本插件不支持，请打开浏览器仿真"
    if code == "submit_http_error":
        return "签到提交被站点拒绝，请稍后重试或打开站点浏览器仿真"
    if code == "unsupported_challenge":
        return "Turnstile 解盾服务不支持该站构建，请联系运维"
    if code == TURNSTILE_UNSUPPORTED_CODE:
        return "该站 Turnstile 形态暂不支持，请反馈给开发者"
    if code == "challenge_page_not_cleared":
        return "签到页被 Cloudflare 挑战，请打开站点浏览器仿真"
    if code == "invalid_request":
        return "Turnstile 签到请求构造错误，请反馈"
    if code in {"payload_too_large", "not_found", "method_not_allowed"}:
        return "Turnstile 解盾服务地址或版本不匹配"
    if exhausted or code in {"solve_timeout", "upstream_unreachable", "cloudflare_rejected", "internal_error"}:
        return "Turnstile 解盾失败" + ("，已重发一次仍未成功，请稍后重试" if exhausted else "，请稍后重试")
    return "Turnstile 解盾失败"


def solve_failure_is_transient(code: str) -> bool:
    """
    按解盾失败的结果码判定是否为瞬时类：瞬时类进重试，持久类不进。

    只认 TRANSIENT_CODES 里的解盾服务码；插件本地核对码（proxy_mismatch 等）与未知码一律按持久类处理。
    """
    return str(code or "").strip() in TRANSIENT_CODES


def merge_failure_messages(*messages: str) -> str:
    """移除动作前缀后去重失败原因，保留不同入口返回的全部实际原因。"""
    reasons = []
    for message in messages:
        for part in re.split(r"[；;]", str(message or "")):
            reason = re.sub(r"^(?:模拟登录|登录|签到)失败\s*[，,:：]?\s*", "", part.strip()).strip()
            key = re.sub(r"\s+", " ", reason).rstrip("！!。.")
            if key and all(key != existing[0] for existing in reasons):
                reasons.append((key, reason))
    return "；".join(reason for _, reason in reasons)


def visible_html(source: str) -> str:
    """移除脚本、注释和显式隐藏内容，避免把模板中的成功提示当作实际结果。"""
    document = etree.HTML(source or "")
    if document is None:
        return ""
    for node in document.xpath(
        "//head | //script | //style | //template | //noscript | //textarea | //comment() | "
        "//*[@hidden or @aria-hidden='true'] | //input[@type='hidden']"
    ):
        parent = node.getparent()
        if parent is not None:
            if node.tail:
                previous = node.getprevious()
                if previous is None:
                    parent.text = (parent.text or "") + node.tail
                else:
                    previous.tail = (previous.tail or "") + node.tail
            parent.remove(node)
    for node in document.xpath("//*[@style]"):
        if re.search(r"(?:display\s*:\s*none|visibility\s*:\s*hidden)", node.get("style", ""), re.IGNORECASE):
            parent = node.getparent()
            if parent is not None:
                parent.remove(node)
    return etree.tostring(document, encoding="unicode", method="html")


def is_challenge_page(source: str) -> bool:
    """识别 Cloudflare、DDoS-GUARD 等挑战与拦截页，先按宿主既有特征，再补充标题和正文。"""
    if not source:
        return False
    if under_challenge(source):
        return True
    lowered = source.lower()
    if any(marker in lowered for marker in CHALLENGE_BODY_MARKERS):
        return True
    document = etree.HTML(source)
    if document is None:
        return False
    title = re.sub(r"\s+", " ", " ".join(document.xpath("//title//text()"))).strip().lower()
    return bool(title) and any(hint in title for hint in CHALLENGE_TITLE_HINTS)


def page_summary(source: str, status: int = None, url: str = None) -> str:
    """
    生成已登录但签到未确认时的页面摘要，供日志定位「站点到底返回了什么」。

    只取页面结构特征（状态码、最终地址、标题、可见 h1/h2、签到入口、验证码图、表单、页面长度），
    不写用户名、ID、魔力值等个人信息，也不写整页 HTML。

    :param source: 签到页源码
    :param status: 响应状态码；未提供时省略
    :param url: 跟随重定向后的最终地址；未提供时省略
    :return: 单行摘要，固定以「页面摘要」开头便于日志检索
    """
    parts = ["页面摘要"]
    if status is not None:
        parts.append(f"status={status}")
    if url:
        parts.append(f"url={url}")
    source = source or ""
    parts.append(f"len={len(source)}")
    document = etree.HTML(source)
    if document is None:
        parts.append("html=unparsed")
        return " ".join(parts)
    title = re.sub(r"\s+", " ", " ".join(document.xpath("//title//text()"))).strip()
    parts.append(f"title={title[:60] or '-'}")
    headings = [re.sub(r"\s+", " ", "".join(node.itertext())).strip()[:40]
                for node in document.xpath("//h1 | //h2")]
    parts.append(f"headings={'|'.join(h for h in headings if h) or '-'}")
    links = document.xpath("//a[contains(@href, 'attendance')]/@href")[:3]
    parts.append(f"attendance_links={'|'.join(links) or '-'}")
    parts.append(f"forms={len(document.xpath('//form'))}")
    captcha_images = document.xpath("//img[contains(@src, 'image.php')]")
    parts.append(f"captcha_img={len(captcha_images)}")
    parts.append(f"cf_turnstile={'yes' if detect_turnstile_shape(source) else 'no'}")
    parts.append(f"slide_gate={'yes' if detect_slide_gate(source) else 'no'}")
    parts.append(f"login_ev={'yes' if has_login_evidence(source) else 'no'}")
    return " ".join(parts)


def has_login_form(source: str) -> bool:
    """仅在可见页面确实要求输入密码时判定 Cookie 登录已失效。"""
    document = etree.HTML(visible_html(source))
    return document is not None and bool(document.xpath(
        "//input[translate(@type, 'PASSWORD', 'password')='password']"
    ))


def has_login_evidence(source: str) -> bool:
    """识别可见的用户导航或退出控件，兼容新模板且排除隐藏模板和登录表单。"""
    # 挑战页自带导航和外链，先排除，避免把人机验证页当成已登录。
    if is_challenge_page(source):
        return False
    source = visible_html(source)
    document = etree.HTML(source)
    if document is None or document.xpath("//input[translate(@type, 'PASSWORD', 'password')='password']"):
        return False
    if SiteUtils.is_logged_in(source):
        return True
    for node in document.xpath("//a | //button | //form | //*[@role='button'] | //shark-icon-button"):
        for attr in ("href", "action", "formaction", "data-url", "onclick", "lay-on"):
            if re.search(r"\b(?:logout|logoff|signout)\b", node.get(attr, ""), re.IGNORECASE):
                return True
        label = re.sub(r"\s+", "", "".join(node.itertext())).lower()
        if node.tag != "form" and label in {"退出登录", "退出登錄", "登出", "logout", "signout"}:
            return True
    return False


def has_signin_evidence(source: str) -> bool:
    """只接受可见的完成状态或本次奖励，未完成表单和否定提示优先拒绝。"""
    # 挑战页上的说明文案不是当天签到凭据。
    if is_challenge_page(source):
        return False
    document = etree.HTML(visible_html(source))
    if document is None or document.xpath("//input[@type='password']"):
        return False
    text = re.sub(r"\s+", " ", " ".join(document.itertext())).strip()
    compact = re.sub(r"\s+", "", text)
    if re.search(r"(?:签到|簽到)(?:失败|失敗|未成功)|(?:未|没有|沒有)(?:签到|簽到)成功", compact):
        return False
    # 带验证码或提交按钮的签到表单仍等待用户操作，页面上的说明不构成成功证据。
    for node in document.xpath("//input[@type='submit'] | //button"):
        label = re.sub(r"\s+", "", node.get("value") or "".join(node.itertext())).lower()
        if label in {"签到", "簽到", "立即签到", "立即簽到", "每日签到", "打卡", "checkin", "checkinnow"}:
            return False
    for node in document.iter():
        label = re.sub(r"\s+", "", "".join(node.itertext()))
        if re.fullmatch(r"(?:您|你)?(?:今天|今日)?(?:尚未|还未|還未|未|没有|沒有)(?:签到|簽到)[！!。.]?", label):
            return False
    for node in document.iter():
        if node.tag == "input" and node.get("type", "").lower() not in {"button", "submit"}:
            continue
        label = re.sub(r"\s+", "", node.get("value") or "".join(node.itertext()))
        if re.fullmatch(
                r"(?:签到成功|簽到成功|(?:今日|今天)(?:已签到|已簽到|已经签到|已經簽到)|已经打卡)[✓✔✅]?[！!。.]?"
                r"(?:[（(]连续\d+天[，,]今日获得\d+魔力值[）)])?",
                label):
            return True
        # 裸状态仅接受独立接口回执或签到状态控件，日历图例和历史单元格不是当天证据。
        if re.fullmatch(r"(?:已签到|已簽到|已经签到|已經簽到)[！!。.]?", label) and (
                re.sub(r"\s+", "", source or "") == label or node.tag in {"input", "button"} or
                (node.tag == "a" and "attendance.php" in node.get("href", ""))):
            return True
    # NexusPHP 的当前用户签到结果；普通奖励说明或累计天数不是当天签到凭据。
    # 学校（btschool）的到账提示是一次性文案“今天签到您获得X点魔力值”，只在签到响应里出现。
    # 萝莉（xloli）等模板的签到回执标题是“哇哦，签到成功啦！”，正文是“这是您签到的第 N 次，已经连续签到 N 天啦！”。
    # 思齐（si-qi.xyz）的签到响应是“恭喜，已成功签到！”加“今日奖励已到账”；已签到页头部为“[签到已得10, 补签卡: 5]”，
    # 由下面的“签到已得N”命中。
    return bool(re.search(
        r"(?:您|你)(?:今天|今日)(?:已(?:经)?签(?:到|过到)|已經簽到)(?:过|過|了)|"
        r"(?:本次|此次)(?:签到|簽到)(?:您)?(?:获得|獲得)(?:了)?\d|(?:签到|簽到)已得\d|"
        r"恭喜[，,]?已成功签到|"
        r"(?:今天|今日)(?:签到|簽到)(?:您|你)?(?:获得|獲得)(?:了)?\d+(?:点|點)魔力值|"
        r"(?:这是|這是)(?:您|你)(?:签(?:到|過)|簽(?:到|過))(?:过|過)?(?:的)?第\d+次",
        compact,
    ) or re.search(
        r"You have already attend, no refresh please\.|"
        r"You have already attended \d+ days, Continuous \d+ days, this time you will get \d+ bonus\.",
        text,
        re.IGNORECASE,
    ))
