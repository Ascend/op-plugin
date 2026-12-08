# torch_npu.npu.mstx.annotate

## 产品支持情况

<!-- npu="A3" id1 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3推理系列产品</term>：支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id3 -->
<!-- npu="910b" id4 -->
- <term>Atlas A2推理系列产品</term>：支持
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas推理系列产品</term>：支持
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas训练系列产品</term>：支持
<!-- end id6 -->

## 功能说明

API级别的打点，可自定义选择目标代码段或目标函数进行耗时采集。

## 函数原型

```python
torch_npu.npu.mstx.annotate(message: str = '', stream=None, domain: str = 'default')
```

## 参数说明

- **message** (`str`)：打点携带信息的字符串。

  使用with语句调用本接口时，该参数必选；使用装饰器调用本接口时，该参数可选，默认使用函数名作为message。

  传入的message字符串长度要求：msPTI场景不能超过255字节。

- **stream** (`torch_npu.npu.Stream`)：可选参数，用于执行打点任务的stream，默认为None。
  
  - 配置为None或不配置时，只标记Host侧的采集耗时。
  - 配置为有效的stream时，标记Host侧和对应Device侧的采集耗时。
  
- **domain** (`str`)：可选参数，指定的domain名称，表示在指定的domain内标记瞬时事件。默认为'default'，表示默认domain，不设置也为默认domain。

## 返回值说明

无

## 调用示例

以下是关键步骤的代码示例，不可直接拷贝运行，仅供参考。

- with语句调用

  ```python
  # 在指定stream上标记名为my_code_range的代码段，采集其执行耗时。
  with torch_npu.npu.mstx.annotate('my_code_range', cur_stream):
      my_code()
  ```

  如上示例中，with语句会对其作用域内的接口执行打点操作，采集该接口耗时。

- 装饰器调用

  ```python
  @torch_npu.npu.mstx.annotate()
  def my_code():
      print("my_code start")
      # 在这里执行需要标记的业务代码。
      print("my_code end")
  ```
  
  如上示例中，默认使用被装饰的函数名作为该打点任务的message。
