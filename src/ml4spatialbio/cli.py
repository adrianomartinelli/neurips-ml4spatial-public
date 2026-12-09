"""The command-line parse that every entrypoint with a config section uses (CFG-7)."""

import sys

from jsonargparse import ArgumentParser, Namespace


def parse(parser: ArgumentParser, args: list[str] | None = None) -> Namespace:
    """`args` (default: the command line) parsed and instantiated by `parser`.

    Refuses an argument that comes after an argument below it: `--a.b ... --a <file>`. Files merge,
    a later file overwriting only the keys it sets, so `--a <file>` can set `a.b` again and drop
    the override without a word; which keys a file sets is not known before the parse, so every
    such order is refused. `--config` is above every key. The key of `--a <file>` and of
    `--a=<file>` is `a`; a repeated key (`--train base.yaml --train corr_on.yaml`) is a merge.

    A config model's validation error is a parser error (exit code 2, no traceback), like a type
    error of the parser. With `--print_config`, the config is printed only if it passes both.
    """
    args = sys.argv[1:] if args is None else args
    run = [arg for arg in args if arg.split("=")[0] != "--print_config"]
    keys = [arg[2:].split("=")[0] for arg in run if arg.startswith("--")]
    for i, key in enumerate(keys):
        early = [f"--{k}" for k in keys[:i] if k != key and (key == "config" or k.startswith(f"{key}."))]
        if early:
            parser.error(f"put {early} after --{key}: a file there can set them again and drop them without a word")
    try:
        init = parser.instantiate(parser.parse_args(run))
    # A model's ValidationError, or jsonargparse's ValueError around it for a union field; the
    # parser's own errors exit inside `parse_args`, and nothing but the parse and the config
    # models runs here.
    except ValueError as error:
        parser.error(str(error))
    if run != args:
        # jsonargparse prints before it validates and instantiates, so it prints only now that the
        # config passed both: a union that lost its member (`kind: null`) or an unsaved checkpoint
        # step would otherwise print and exit 0. It prints and exits.
        parser.parse_args(args)
    return init
