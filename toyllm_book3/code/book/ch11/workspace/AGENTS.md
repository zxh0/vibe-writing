# stats

一个很小的统计工具：`stats.py` 里放函数，测试放在 `tests/`。

## 检查

跑检查用 `make check`。它做的是 `python3 -m unittest discover -s tests -q`。
这个项目的测试都用 `unittest` 写，不要换成 `pytest`。

## 约定

- 统计函数写在 `stats.py`，测试写在 `tests/`，一个函数一个测试文件。
- 所有对外的统计函数，对空输入返回 `None`，不抛异常。
- 新增对外函数要在 `docs/api.md` 里登记一行，格式照旧。
- `build/` 里的文件是脚本生成的，不要手改。
