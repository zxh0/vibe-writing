# stats

一个很小的统计工具：函数放 `stats.py`，测试和它同级，文件名 `test_<函数名>.py`。

## 检查

跑检查用 `make check`。它做的是 `python3 -m unittest discover -q`。
这个项目的测试都用 `unittest` 写，不要换成 `pytest`。

## 约定

- 统计函数写在 `stats.py`，测试放在仓库根目录，一个函数一个文件。
- 所有对外的统计函数，对空输入返回 `None`，不抛异常。
- 新增对外函数要在 `docs/api.md` 里登记一行，格式照旧。
- `build/` 里的文件是脚本生成的，不要手改。
