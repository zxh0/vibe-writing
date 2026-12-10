# 第八章代码

这一章的实验都围绕一件事：终端是一对设备文件，往里写字节，从里读字节。所以没有人按键也能做实验。

* `flow.py`：一段字节的旅程。开一对伪终端，让子进程坐在里面，我们从外面写字节。`stty` 看这个终端的设置，`echo`、`kill`、`eof`、`intr` 看行规程怎么处理退格、Ctrl+W、Ctrl+D、Ctrl+C，`raw` 和 `rawintr` 看同一串字节在 raw 模式下的差别。
* `keys.py`：按键的字节表。主端扮演终端模拟器，喂进去的就是模拟器发出的那串字节。`--cooked` 换成行缓冲模式，看方向键怎么压在驱动里等回车。
* `size.py`：窗口大小存在驱动里，改它的时候前台进程组收到 SIGWINCH。
* `screen.py`：一个只认常用序列的小终端模型。光标移动、三种擦除、主屏幕与备用屏幕，够这一章用。它不知道颜色，也不管字符宽度。
* `modes.py`：把控制序列喂给 `screen.py`，看屏幕变成什么样。擦除、覆盖着写留下的尾巴、备用屏幕的进出都在这里。
* `spin.py`：会转圈的等待动画。`--wrong` 是每帧换一行的写法，用来对比；`--ticks N` 画 N 帧就退出，方便录。
* `input.py`：能左右移动光标的输入框。raw 模式、自己维护缓冲区和光标、自己重画。
* `capture.py`：把 `spin.py` 和 `input.py` 放进 pty 里跑，扮演用户按键，把输出喂给 `screen.py` 逐帧打印。`spin`、`wrong`、`input` 三种。

全部只要标准库，不需要装东西：

```bash
python3 flow.py stty
python3 flow.py echo
python3 keys.py
python3 keys.py --cooked
python3 size.py
python3 modes.py
python3 capture.py spin
python3 capture.py input
```

`data/results.txt` 是上面这些命令一次跑完的完整输出（2026-12-08，macOS 14.8.9，Python 3.13.12），正文引的都是它。要重新生成：

```bash
for d in stty echo kill eof intr raw rawintr; do python3 flow.py $d; done
python3 keys.py; python3 keys.py --cooked
python3 size.py; python3 modes.py
python3 capture.py spin; python3 capture.py wrong; python3 capture.py input
```

## 两个坑

`input.py` 会把终端切成 raw 模式。如果程序被强杀、`finally` 没跑到，终端会留在 raw 状态：没有回显、没有信号、Ctrl+C 无效。真遇到了，敲 `reset` 回车（或者关掉这个终端窗口）。

`flow.py` 和 `keys.py` 里的子进程会先打一个 `\x02READY`，父进程等它出现再开始写字节。这不是装饰：子进程要先把自己的终端设成 raw，晚到的字节就会被行规程处理掉，实验看到的就不是 raw 模式的样子了。
