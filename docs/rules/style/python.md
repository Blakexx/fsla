---
id: style/python
rule: Python passes ruff's selected rules, annotates its public signatures and runs a module's logic under main().
applies-to:
  - "fsla/**"
  - "tools/**"
  - "measure/**"
  - "hardware/**"
  - "bazel/**"
  - "tests/**"
enforced-by: //:ruff, //:ruff_e3, //:ratchet_line_length (E501 at the line length); review: annotations and main()
---
## Good

```
def pad_call(call: Call, grain: int) -> Call:
    ...

if __name__ == "__main__":
    sys.exit(main())
```

## Bad

```
from ..ops import *          # a relative star import
print("debug", x)            # a print in library code
```
