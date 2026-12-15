"""Prompts, pickers and input parsers shared by the menus (cli, ml, cube, filters.svo)."""

from typing import Sequence, Optional, List, Union, Tuple
import importlib.util
import os
import re
import shutil
import sys
import textwrap
import traceback

from .terminal_plots import terminal_color_enabled, terminal_width


def ordered_range(low: float, high: float) -> Tuple[float, float]:
    """``(low, high)`` as given; ValueError when ``low`` is above ``high``.

    The one rule for a range typed at a menu prompt, given as a CLI flag or given to the API (the ML
    completer, SED.fetch's bounds, the grid finder): a reversed range is neither swapped nor asked for
    again. Equal ends are a range of one value.
    """
    if low > high:
        raise ValueError(f"The range {low:g} to {high:g} is reversed: give the lower end first")
    return low, high


def parse_numeric_range(raw: str) -> Optional[Tuple[float, float]]:
    """Parse two numbers separated by comma, whitespace, colon, ``..`` or dash.

    None when ``raw`` is not two numbers; ValueError when they are reversed (``ordered_range``).
    """
    text = raw.strip()
    if not text:
        return None
    match = re.fullmatch(
        r"\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
        r"\s*(?:,|:|\.\.|\s+|-)\s*"
        r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)\s*",
        text,
    )
    if match is None:
        return None
    return ordered_range(*(float(value) for value in match.groups()))


def parse_multi_selection(spec: str, total: int) -> list[int]:
    """Parse 1-based IDs such as ``1,3-5`` into unique 0-based indexes; ValueError for one outside 1..total."""
    chosen: set[int] = set()
    for chunk in (part.strip() for part in spec.split(",")):
        if not chunk:
            continue
        first, _, last = chunk.partition("-")
        start, end = sorted((int(first), int(last or first)))
        if start < 1 or end > total:
            raise ValueError(f"Selection out of bounds: {chunk}")
        chosen.update(range(start - 1, end))
    return sorted(chosen)


def ask(prompt: str, read, valid: str):
    """The one way the menus ask a question: ``read(answer)`` of the line typed at ``prompt``, stripped.

    An answer ``read`` refuses (ValueError or LookupError) is not valid: ``valid``, one line listing the valid
    answers, is printed and the same question is asked again. End of input (EOFError) is not caught, so a closed
    stdin ends the question at once.
    """
    while True:
        raw = input(prompt).strip()
        try:
            return read(raw)
        except (ValueError, LookupError):
            print(f"  {valid}")


def numbered(raw: str, items: Sequence):
    """The one of ``items`` whose number, counted from 1, is ``raw``; ValueError for any other answer."""
    if not raw.isdecimal() or not 1 <= int(raw) <= len(items):
        raise ValueError(raw)
    return items[int(raw) - 1]


#: What leaves a numbered list, typed in any case: back to the list or menu before it. The main menu, which has
#: nothing before it, quits on 0 and q.
BACK = ("0", "q", "b", "quit", "exit", "back")
_BACK_KEYS = "0/q/b = back"


def list_keys(count: int, default: Optional[int] = None, also: str = "", leave: str = _BACK_KEYS) -> str:
    """What a numbered list of ``count`` items takes, in the one short form every list shows at its prompt, like
    ``1-5, Enter = 1, 0/q/b = back``: the numbers, ``also`` (what else the list reads, such as a name), Enter where
    ``default`` (an index) is marked "[Enter]" in the list, and what leaves it."""
    parts = (f"1-{count}" if count > 1 else "1", also, f"Enter = {default + 1}" if default is not None else "", leave)
    return ", ".join(part for part in parts if part)


def menu_choice(items: Sequence, default: Optional[int] = None, read=None, also: str = "", leave: str = _BACK_KEYS):
    """The one way a numbered list, already printed, is answered: the one of ``items`` whose number, counted from
    1, is typed.

    0, q or b (BACK) goes back: None. Enter gives the item at ``default`` (an index), which the list marks
    "[Enter]"; with no default Enter asks again, as any other answer does. ``read(raw)`` reads what a list takes
    instead of one number (a name, several numbers), which ``also`` names in the prompt (list_keys); ``leave``
    says there where 0, q or b leads, for a list with nothing before it.
    """
    keys = list_keys(len(items), default, also, leave)

    def answer(raw):
        if raw.lower() in BACK:
            return None
        if not raw and default is not None:
            return items[default]
        return read(raw) if read and raw else numbered(raw, items)

    return ask(f"[{keys}] > ", answer, f"Valid answers: {keys}.")


def ask_choice(choices: Sequence[str], default: Optional[int] = None, words: Sequence[str] = (),
               leave: str = _BACK_KEYS) -> Optional[int]:
    """Print ``choices`` numbered from 1, "[Enter]" beside the ``default`` one (an index), and return the index of
    the one whose number is typed, as menu_choice reads it: None for 0, q or b (back). ``words``, one per choice,
    are accepted too, in any case."""
    for number, choice in enumerate(choices, 1):
        print(textwrap.fill(f"  {number}) {choice}" + ("  [Enter]" if number - 1 == default else ""), terminal_width(),
                            subsequent_indent="     ", break_on_hyphens=False, break_long_words=False))
    by_word = {word.lower(): index for index, word in enumerate(words)}
    indexes = range(len(choices))
    return menu_choice(indexes, default,
                       lambda raw: by_word[raw.lower()] if raw.lower() in by_word else numbered(raw, indexes),
                       leave=leave)


def ask_option(prompt: str, options: Sequence[str], default: Optional[str] = None) -> str:
    """The one of ``options`` typed (any case); a blank answer gives ``default`` if there is one. Any other
    answer asks again."""
    by_name = {o.lower(): o for o in options}
    return ask(prompt, lambda raw: default if not raw and default is not None else by_name[raw.lower()],
               "Valid answers: " + ", ".join(options) + (f"; Enter for {default}." if default is not None else "."))


def ask_yes(prompt: str, default: bool = False) -> bool:
    """A [y/N] question, or [Y/n] when ``default`` is true: y or yes, n or no, and Enter for the default. Any
    other answer asks again."""
    answers = {"y": True, "yes": True, "n": False, "no": False, "": default}
    return ask(prompt, lambda raw: answers[raw.lower()],
               f"Answer y or n, or press Enter for {'yes' if default else 'no'}.")


def ask_range(prompt: str) -> Optional[Tuple[float, float]]:
    """The range typed, like '3500,8000'; None for a blank answer (no cut). Anything else, a reversed range
    among it, asks again."""
    def read(raw):
        parsed = parse_numeric_range(raw)
        if raw and parsed is None:
            raise ValueError(raw)
        return parsed

    return ask(prompt, read, "Enter two numbers, the lower first, like 3500,8000, or leave it blank for no cut.")


def wrap(text: str, width: Optional[int] = None, indent: str = "", hanging: str = "") -> str:
    """``text`` filled to the terminal width; URLs and hyphenated words are never split."""
    return textwrap.fill(" ".join(str(text).split()), width or terminal_width(),
                         initial_indent=indent, subsequent_indent=hanging,
                         break_on_hyphens=False, break_long_words=False)


def cut(text: str, width: int) -> str:
    """``text`` cut to ``width`` characters, ending in '…' when anything was removed."""
    return text if len(text) <= width else text[:max(width - 1, 0)] + "…"


def banner(title: str) -> None:
    """``title`` between two rules of '=', after a blank line."""
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


def section(title: str) -> None:
    """``title`` between two rules of '-', after a blank line."""
    print("\n" + "-" * 60)
    print(title)
    print("-" * 60)


_ANSI = {"bold": "\x1b[1m", "dim": "\x1b[2m", "red": "\x1b[31m", "green": "\x1b[32m", "yellow": "\x1b[33m",
         "blue": "\x1b[34m", "cyan": "\x1b[36m", "reset": "\x1b[0m"}


def _ansi(use_color: bool, *names: str) -> List[str]:
    """The ANSI codes of ``names`` (keys of _ANSI), or empty strings when ``use_color`` is false."""
    return [_ANSI[name] if use_color else "" for name in names]


#: ``default`` of :func:`ask_number` when a blank answer is not allowed (None is a default).
NO_DEFAULT = object()

#: Optional packages a workflow may import, and the extra (pyproject.toml) that installs each.
OPTIONAL_EXTRAS = {"scipy": "full", "torch": "full", "sklearn": "full", "optuna": "ml-tune"}
_PIP_NAMES = {"sklearn": "scikit-learn"}


def missing_packages(modules: Sequence[str]) -> Optional[str]:
    """``Error: missing <packages>: pip install "sed-tools[<extra>]"`` for those of ``modules``
    (keys of OPTIONAL_EXTRAS) that are not installed; None when all are."""
    missing = [m for m in modules if importlib.util.find_spec(m) is None]
    if not missing:
        return None
    extras = ",".join(sorted({OPTIONAL_EXTRAS[m] for m in missing}))
    return f"Error: missing {', '.join(_PIP_NAMES.get(m, m) for m in missing)}: pip install \"sed-tools[{extras}]\""


def missing_package_error(exc: ImportError) -> Optional[str]:
    """The missing_packages line for an optional package that failed to import, else None (a bug)."""
    root = (exc.name or "").split(".")[0]
    return missing_packages([root]) if root in OPTIONAL_EXTRAS else None


def report_error(exc: Exception) -> None:
    """The one rule for an error a command or a menu task raises: ``sed-tools: error: <message>`` on stderr, one
    line and no traceback, whatever its type; with SED_TOOLS_DEBUG=1 the traceback comes first.

    A missing optional package gets its own line, which names what to install. An error raised without a message
    is named by its kind in plain words: its class name as words, and "no more input" for the end of input
    (input() gives that no message at a terminal, and "EOF when reading a line" otherwise).
    """
    missing = missing_package_error(exc) if isinstance(exc, ImportError) else None
    if missing:
        print(missing, file=sys.stderr)
        return
    if os.environ.get("SED_TOOLS_DEBUG") == "1":
        traceback.print_exception(type(exc), exc, exc.__traceback__)
    message = str(exc)
    if isinstance(exc, EOFError) and message in ("", "EOF when reading a line"):
        message = "no more input"
    kind = re.sub("(?<=[a-z])(?=[A-Z])", " ", type(exc).__name__).lower()
    print(f"sed-tools: error: {message or kind}", file=sys.stderr)


def run_command(command) -> int:
    """The exit status of ``command()``, a command-line program's body: its own, 1 after an error
    (:func:`report_error`) and 130 after Ctrl-C."""
    try:
        return command()
    except KeyboardInterrupt:
        print("\nsed-tools: interrupted", file=sys.stderr)
        return 130
    except Exception as exc:
        report_error(exc)
        return 1


def refused_without(*modules: str) -> bool:
    """True, after printing :func:`missing_packages` on stderr, when any of ``modules`` is not installed.

    The interactive menus ask it when an action is chosen, before that action's questions.
    """
    message = missing_packages(modules)
    if message:
        print(message, file=sys.stderr)
    return message is not None


def ask_number(prompt: str, default=NO_DEFAULT, *, whole: bool = False, words: Sequence[str] = (),
               at_least: Optional[float] = None):
    """The number typed (an int if ``whole``), or the one of ``words`` typed.

    A blank answer gives ``default`` when there is one (None included). Anything else, and a number below
    ``at_least`` when that is given, asks again.
    """
    def read(raw):
        if not raw and default is not NO_DEFAULT:
            value = default
        elif raw.lower() in words:
            return raw.lower()
        else:
            value = int(raw) if whole else float(raw)
        if at_least is not None and value < at_least:
            raise ValueError(raw)
        return value

    valid = "Enter a whole number" if whole else "Enter a number"
    valid += f" of {at_least:g} or more" if at_least is not None else ""
    valid += "".join(f", or {word}" for word in words)
    return ask(prompt, read, valid + (", or press Enter for the default." if default is not NO_DEFAULT else "."))


def ask_numbers(prompt: str) -> List[float]:
    """The comma-separated numbers typed; anything else asks again."""
    return ask(prompt, lambda raw: [float(token) for token in raw.split(",")],
               "Enter numbers separated by commas, like 5000,5500,6000.")


def prompt_choice(
    options: Sequence,
    label: str,
    page_size: int = 100,
    max_label: int = -1,
    min_cols: int = 1,
    max_cols: int = 3,
    use_color: bool = True,
    multi: bool = False,
) -> Union[int, List[int], None]:
    """Plain-ASCII picker with stable IDs, paging, grid columns, and simple filters.

    Returns the chosen index, or with multi=True (input like "1, 3-5") a list of
    indices; None for 0, q or b (BACK: back, as in every numbered list). Enter shows the list again.
    """
    if not options:
        print(f"No {label} options available.")
        return None

    labels: List[str] = [getattr(o, "label", str(o)) for o in options]
    if max_label < 0:
        # Each column holds a 6-character id ("  12. ") before the label.
        max_label = max(map(len, labels)) + 6
    N = len(labels)
    # A page is never taller than the terminal, so its first rows do not scroll away.
    page_size = min(page_size, _layout(max_label, min_cols, max_cols)[1] * _rows_on_screen())
    page = 1
    filt: Optional[Tuple[str, str]] = None  # ('substr'|'neg'|'regex', pattern)

    use_color = use_color and terminal_color_enabled("auto")
    DIM, RED, RESET = _ansi(use_color, "dim", "red", "reset")

    while True:
        kept = _apply_filter(labels, filt)
        if not kept:
            print(f"{RED}No matches for filter.{RESET}")
            inp = input(f"{DIM}Press Enter to clear the filter [{_BACK_KEYS}]: {RESET}").strip()
            if inp.lower() in BACK: return None
            filt = None
            page = 1
            continue

        pages = (len(kept) + page_size - 1) // page_size
        page = min(max(page, 1), pages)
        start = (page - 1) * page_size
        end = min(start + page_size, len(kept))

        _print_page(label, labels, kept[start:end], max_label, min_cols, max_cols, use_color)
        if pages > 1:
            ftxt = (f' {DIM}filter="!{filt[1]}"{RESET}' if filt and filt[0] == "neg" else
                   f' {DIM}filter="//{filt[1]}"{RESET}' if filt else "")
            print(f"{DIM}Page {page}/{pages}{ftxt}{RESET}")
        print(_controls(end < len(kept), multi, use_color))

        inp = input("> ").strip()
        if not inp: continue
        low = inp.lower()

        if low in BACK: return None
        if low == "n": page += 1; continue
        if low == "p": page -= 1; continue
        if low.startswith("g "):
            parts = low.split()
            if len(parts) == 2 and parts[1].isdigit(): page = int(parts[1])
            continue
        if low == "clear": filt = None; page = 1; continue
        if low.startswith("//"):
            filt = _regex_filter(inp[2:].strip(), filt, RED, RESET); page = 1; continue
        if low.startswith("!"): patt = inp[1:].strip(); filt = ("neg", patt) if patt else None; page = 1; continue
        if low.startswith("/"): patt = inp[1:].strip(); filt = ("substr", patt) if patt else None; page = 1; continue
        if low.startswith("id "):
            parts = low.split()
            if len(parts) == 2 and parts[1].isdigit():
                k = int(parts[1])
                if 1 <= k <= N: return [k - 1] if multi else k - 1
            print(f"{RED}Enter a number from 1 to {N}.{RESET}")
            continue

        if multi and re.fullmatch(r"[\d\s,-]+", inp):
            try:
                selected = parse_multi_selection(inp, N)
            except ValueError as exc:
                print(f"{RED}{exc}{RESET}")
                continue
            if selected:
                return selected
            continue

        if not multi and inp.isdigit():
            k = int(inp)
            if 1 <= k <= N: return k - 1
            print(f"{RED}Enter a number from 1 to {N}.{RESET}")
            continue

        # Default to substring filter
        filt = ("substr", inp); page = 1


def _apply_filter(labels: List[str], filt: Optional[Tuple[str, str]]) -> List[int]:
    """Indices of the labels that pass the filter (all of them without one)."""
    idx = list(range(len(labels)))
    if not filt:
        return idx
    kind, patt = filt
    if kind == "substr":
        return [i for i in idx if patt.lower() in labels[i].lower()]
    if kind == "neg":
        return [i for i in idx if patt.lower() not in labels[i].lower()]
    regex = re.compile(patt, re.IGNORECASE)  # checked by _regex_filter when it was entered
    return [i for i in idx if regex.search(labels[i])]


def _regex_filter(patt: str, current: Optional[Tuple[str, str]], red: str, reset: str):
    """The filter for '//PATTERN'; an invalid pattern is reported and the current filter kept."""
    if not patt:
        return None
    try:
        re.compile(patt, re.IGNORECASE)
    except re.error as exc:
        print(f"{red}Invalid regular expression {patt!r}: {exc}{reset}")
        return current
    return ("regex", patt)


def _print_page(label: str, labels: List[str], chunk: List[int], max_label: int,
                min_cols: int, max_cols: int, use_color: bool) -> None:
    """The heading and one page of numbered labels, laid out in columns (down each column first)."""
    BOLD, CYAN, RESET = _ansi(use_color, "bold", "cyan", "reset")
    col_width, n_cols = _layout(max_label, min_cols, max_cols)
    n_rows = (len(chunk) + n_cols - 1) // n_cols
    room = col_width - 6

    print(f"\n{BOLD}{label}{RESET}")
    print("=" * min(terminal_width(), 60))
    for row in range(n_rows):
        items = (f"{CYAN}{i + 1:4d}.{RESET} {cut(labels[i], room).ljust(room)}" for i in chunk[row::n_rows])
        print("  ".join(items))
    print()


def _layout(max_label: int, min_cols: int, max_cols: int) -> Tuple[int, int]:
    """Column width and number of columns for entries up to ``max_label`` wide.

    A single column may use the whole line, so a label is cut only when the terminal is narrower than it.
    """
    usable = terminal_width() - 10
    col_width = min(usable, max_label)
    n_cols = max(min_cols, min(max_cols, usable // col_width))
    if n_cols == 1:
        col_width = min(terminal_width() - 1, max_label)
    return col_width, n_cols


def _rows_on_screen() -> int:
    """Rows of entries that fit on the terminal with the heading, page and control lines and prompt."""
    return max(10, shutil.get_terminal_size(fallback=(80, 24)).lines - 8)


def _controls(more_pages: bool, multi: bool, use_color: bool) -> str:
    """The line listing the commands the picker accepts."""
    DIM, RESET = _ansi(use_color, "dim", "reset")
    controls = DIM + ("n, p, g <page>, " if more_pages else "") + "/text, !text, //regex, "
    controls += "list (1,3) or range (1-5), " if multi else "id <N> (or just N), "
    return controls + "clear, " + _BACK_KEYS + RESET
