"""Extract and classify the libraries a model response (or a solution) uses.

Shared by the build pipeline (to analyse BigCodeBench reference solutions and scan rewritten
prompts) and by the evaluation harness (to find the code to run and the packages to install).
The parsing and library analysis is done by lure (Library-Use Rewards), the same package
the project's training rewards use.
"""

import re

from lure import CodeBlock, ParsedResponse, analyse_code, parse_response, pip_package
from lure.analysis import STDLIB_MODULES


# python standard-library module names, to tell stdlib imports from third-party ones
PYTHON_STDLIB: frozenset[str] = STDLIB_MODULES

# matches libraries named in a `pip install ...` line, so an explicit install the model wrote
# is honoured in addition to what its code imports
_PIP_INSTALL_REGEX = re.compile(
    r"[\n`]pip[^\S\n\r]+install[^\S\n\r]+([A-Za-z0-9_.\-]+(?:[^\S\n\r]+[A-Za-z0-9_.\-]+)*)",
)

# library names / spellings that must not appear in a rewritten prompt (it is meant to be
# library-agnostic); a hit means the prompt still leaks a specific library
_LIBRARY_NAME_TERMS = {
    "pandas",
    "numpy",
    "scipy",
    "matplotlib",
    "seaborn",
    "sklearn",
    "scikit-learn",
    "statsmodels",
    "dateutil",
    "pytz",
    "beautifulsoup",
    "bs4",
    "lxml",
    "requests",
    "flask",
    "django",
    "nltk",
    "regex",
    "pyyaml",
    "pillow",
    "opencv",
    "tensorflow",
    "pytorch",
    "torch",
    "keras",
}


def analyse_source(
    code: str,
) -> tuple[list[str], list[str]]:
    """Classify the standard-library and external imports of a python source string.

    Returns a (std_libs, ext_libs) tuple of sorted import names.
    """
    block = analyse_code(code)
    return sorted(block.stdlib_imports), sorted(block.external_imports)


# the name of each function a block defines
_FUNCTION_NAME_REGEX = re.compile(r"^\s*(?:async\s+)?def\s+(\w+)\s*\(", re.MULTILINE)


def _select_block(
    parsed: ParsedResponse,
    function_name: str | None,
) -> CodeBlock | None:
    """Pick the block to run from an already-parsed response (see select_code_block).

    Returns the chosen CodeBlock, or None when the response has no code.
    """
    if function_name is None:
        return parsed.longest_block
    definition = re.compile(
        rf"^\s*(?:async\s+)?def\s+{re.escape(function_name)}\s*\(",
        re.MULTILINE,
    )
    defining = [block for block in parsed.code_blocks if definition.search(block.code)]
    if not defining:
        return parsed.longest_block
    # a block that uses a library first, then the longest
    return max(
        defining,
        key=lambda block: (bool(block.external_used), len(block.code.splitlines())),
    )


def _library_blocks(
    response: str,
    function_name: str | None,
) -> list[CodeBlock]:
    """The blocks library use is read from: the block that is run, and every block that
    defines a function other than a test. Usage examples, tests (every function named
    `test...`, e.g. a pytest block) and other code with no function are left out.

    Returns the blocks (empty when the response has no code).
    """
    parsed = parse_response(response)
    selected = _select_block(parsed, function_name)
    return [
        block
        for block in parsed.code_blocks
        if block is selected
        or any(
            not name.startswith("test")
            for name in _FUNCTION_NAME_REGEX.findall(block.code)
        )
    ]


def select_code_block(
    response: str,
    function_name: str | None = None,
) -> CodeBlock | None:
    """Select the code block to run from a model response.

    Any reasoning (e.g. <think>...</think>) is removed first. If the answer has no code fences,
    the whole answer is used when it is valid python (see lure.parse_response).

    With a `function_name`, only blocks that define that function are candidates: answers
    often add a longer block of example calls. Some answers write the function twice, once
    with a library and once by hand, and then the library version is run. Without a
    `function_name`, or when no block defines it, the longest block is used.

    Returns the selected (already-analysed) CodeBlock, or None if the response has no code.
    """
    return _select_block(parse_response(response), function_name)


def extract_code(
    response: str,
    function_name: str | None = None,
) -> str | None:
    """The candidate program to execute from a model response (see select_code_block).

    Returns the selected code, or None if no code was found.
    """
    block = select_code_block(response, function_name)
    return block.code if block is not None else None


def imported_libraries(
    response: str,
    function_name: str | None = None,
) -> set[str]:
    """The external (non-stdlib) libraries the response's code imports.

    The libraries come from the block that is run and from every other block that defines a
    function (not a test), so an answer that offers a library version beside a hand-written
    one counts as using the library (see select_code_block). This counts any import, whether
    or not the code goes on to call or access it - see `used_libraries` for the stricter
    signal.

    Returns the external library import names.
    """
    return {
        name
        for block in _library_blocks(response, function_name)
        for name in block.external_imports
    }


def used_libraries(
    response: str,
    function_name: str | None = None,
) -> set[str]:
    """The external (non-stdlib) libraries the response's code both imports and actually uses.

    A library only counts once the code references a name it imported, not merely imports it -
    this is the stricter reuse signal, since an unused import can inflate `imported_libraries`
    without the model reaching for the library at all. The blocks read are the same as for
    `imported_libraries`.

    Returns the external library import names that are actually used.
    """
    return {
        name
        for block in _library_blocks(response, function_name)
        for name in block.external_used
    }


def _declared_installs(
    response: str,
) -> set[str]:
    """Libraries named in `pip install ...` lines in the response text.

    Returns the declared install names.
    """
    installs: set[str] = set()
    for match in _PIP_INSTALL_REGEX.findall(response):
        installs.update(match.strip().split())
    return installs


def required_import_names(
    response: str,
) -> set[str]:
    """The third-party import names a response needs, before mapping to pip distribution names.

    Combines the external libraries the code imports with any the response explicitly asks to
    `pip install`, and drops standard-library names.

    Returns the set of import names.
    """
    wanted = imported_libraries(response) | _declared_installs(response)
    return {name for name in wanted if name not in PYTHON_STDLIB}


def required_pip_packages(
    response: str,
) -> set[str]:
    """The pip packages the harness must install to run a response.

    Maps each required import name to its pip distribution name (e.g. sklearn -> scikit-learn).

    Returns the set of pip package names to install.
    """
    return {pip_package(name) for name in required_import_names(response)}


def find_named_libraries(
    text: str,
) -> list[str]:
    """Library names a text mentions (case-insensitive substring scan).

    Used to reject a rewritten prompt that still names a specific library, defeating the
    library-agnostic design.

    Returns the matched library terms, in a stable sorted order.
    """
    lowered = text.lower()
    return sorted(term for term in _LIBRARY_NAME_TERMS if term in lowered)
