# helpconv

Convert the help text of `.m` files between MATLAB style and Octave Texinfo, and live-code
scripts to publish markup. Standard library only (Python 3.10+), so the build can run it with a
plain `python3`.

This is a standalone copy of `tools/helpconv` (version 0.1.0) of the octllm repository, kept here
so that mexopencv does not depend on it. The two copies are not synchronised.

## Commands

```sh
helpconv m2texi  FILE...   # plain-text (MATLAB-style) help -> Texinfo docstring
helpconv texi2m  FILE...   # Texinfo docstring -> MATLAB-style help
helpconv live2pub FILE     # live-code .m (%[text] Markdown) -> script with publish markup
helpconv pub2live FILE     # script with publish markup -> live-code text (no appendix)
```

`m2texi` and `texi2m` take files, or folders (their `.m` files; with `--recursive` the subfolders
too), and one of:

- nothing: print the converted file;
- `-o OUT`: write the converted file (one input file);
- `--in-place`: rewrite the files (for the copies a build makes, never for upstream sources);
- `--docstring`: print only the new help text, without comment marks.

`texi2m --place after` (the default) writes the help right after the `function` line, where
MATLAB looks for it; `--place keep` leaves it where it is.

Exit status: `0` something was converted, `2` nothing was (no help, already Texinfo, a script;
the reason goes to stderr), `1` an error (a Texinfo command that is not supported, unreadable
file).

Only the help block of a file changes: the rest of the file stays byte for byte the same, with
its line endings. The copyright and provenance comments are not part of the help and are kept.

## What `m2texi` recognises

It reads the free-form help that MATLAB code has, and keeps what it cannot classify, so that no
text is lost:

- the H1 line (`NAME - summary`, `NAME  summary`) becomes the first sentence;
- call forms (`Usage: [a, b] = name(x, y)`, or any line that calls the function before the
  argument list) become `@deftypefn` and `@deftypefnx` lines. With none, the call form of the
  `function` line is used;
- `Arguments:`, `Inputs:`, `Returns:`, `Outputs:` lists written `name - description` (also with a
  default value column) become `@table @asis` with `@var{name}` items;
- lines starting with `>>`, indented lines, and aligned columns become `@example`;
- `- item` lines become `@itemize`;
- `See also` becomes `@seealso`, the names in lower case.

It does not rewrite the prose (no change of voice or wrapping), and it does not mark the names
in the prose with `@var`: review the result.

`texi2m` supports the Texinfo of the cheatsheet (`@var`, `@code`, `@example`, `@table`,
`@itemize`, `@seealso`, ...). An unknown command is an error that names the line.

## Live-code files

`live2pub` turns `%[text]` lines into `%%` cells and publish markup (`**b**` to `*b*`, `*i*` to
`_i_`, `` `c` `` to `|c|`, lists, links, images, `$...$` kept) and removes the output markers and
the appendix. Other `%[...]` marker lines are dropped with a warning. `pub2live` goes back, for
the text and the code only. The format of the appendix is not documented here
(it was not confirmed), so none is written.

## Development

```sh
cd tools/helpconv
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

## The Markdown help of mexopencv

The `src/*/+cv/*.m` files of mexopencv are help stubs (no `function` line, only comments) next to
the `.mex` files, and four of them are function files. Their help is Markdown, and `m2texi` reads
it (`--dialect markdown`; `auto`, the default, uses it for every stub and for help that has `#`
headings or `* __name__` items):

- `%RESIZE  Resizes an image` is the summary;
- the indented lines that follow are the call forms (`dst = cv.resize(src, dsize)`,
  `[...] = cv.f(..., 'OptionName',optionValue, ...)`, `[a,~] = ...`, `[x,y]` arguments), each a
  `@deftypefn` or `@deftypefnx`. The name comes from the path (`+cv/resize.m` is `cv.resize`) or
  from the call forms;
- `## Input`, `## Options`, `# Title`... become a bold line (`@strong`);
- `* __name__ text` lists become `@table @asis` (several names, `__...__`, and nested lists
  included). The names under `## Input` and `## Output` are `@var`; all the others (options,
  values, struct fields) are `@qcode`, so they keep their case in the plain-text help. A list where an item has no `__name__` becomes `@itemize`, and `1.` lists
  `@enumerate`;
- blocks indented by four spaces and ``` fences become `@example`;
- `` `code` `` is `@code`, `**b**` and `__b__` are `@strong`, `*i*` is `@emph`, `[t](url)` and
  `![t](url)` are `@uref`, `&#8660;` is `<=>`, and `>` quotes are paragraphs;
- the last `See also:` paragraph becomes `@seealso`.

The new help keeps the `%` comment mark, so the file stays valid MATLAB. The class files
(`classdef`, 204 of them) are not converted: `m2texi` leaves them unchanged, and says so.
`texi2m` writes the plain MATLAB style, not this Markdown.

## In the build

It is off by default and for Octave only. With it on, the build converts the `.m` files copied to
`dist/<tag>/+cv` (so `help cv.resize` is formatted in Octave); `src/` is not touched.

```sh
make WITH_OCTAVE=true WITH_CONTRIB=true HELPCONV=true all contrib   # Makefile (PYTHON=python3)
```

```matlab
mexopencv.make('opencv_contrib',true, 'helpconv',true)               % Windows, Octave
```

It needs Python 3.10 or later (`python3`, `python`, or `py -3` on Windows) and no package. A
file that is a class or already Texinfo is left alone (exit status 2 is not an error). Every `.m`
file of the output folder that is not converted yet is converted, so the option can be switched on
for an existing folder. To switch it off again, run `clean`: converted copies stay converted.

## Limits in this repository

- The tool only changes copies: the build runs it on `dist/<tag>/+cv`, never on `src/` (see below).
- The prose is not edited, so a sentence like "The function cv.resize resizes..." keeps its
  words, without `@code`.
