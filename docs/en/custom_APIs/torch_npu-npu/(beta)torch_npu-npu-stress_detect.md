# (beta) torch\_npu.npu.stress\_detect

## Supported Products

<!-- npu="950" id1 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id3 -->

## Function

Provides an online accuracy detection API for model invocation. It is mainly implemented through the `torch_npu.npu.stress_detect` API, which conducts stress tests on the hardware to check for silent accuracy issues.

## Prototype

```python
torch_npu.npu.stress_detect(detect_type="aic")
```

## Parameters

**`detect_type`** (`str`): Optional. Can be set to `aic` or `hccs`, representing hardware online accuracy detection and HCCS link online accuracy detection, respectively. If set to other values, it will directly return 1 (indicating execution failure). The default value is `aic`.

> [!NOTE]  
> When `detect_type` is configured as `hccs`, a sub-communication domain for all native cards is first created based on the global communication domain, and then an HCCS link stress test is performed on this sub-communication domain.

## Return Values

- The return value of this API is an `int` that indicates the error type. The valid values are as follows:

    - 0: Online accuracy check passed.

    - 1: Online accuracy detection test case execution failed.

    - 2: Online accuracy check failed, hardware malfunction.

- If the following exception occurs, it indicates a voltage recovery failure. See ["Comprehensive Detection"](https://gitcode.com/cann/oam-tools/blob/9.3.0/docs/en/user_guide/asys/comprehensive_detection.md) section in "CANN Fault Handling" to manually restore the voltage or reboot.

    ```text
    Stress detect error. Error code is 574007. Error message is Voltage recovery failed.
    ```

## Constraints

- Using the online accuracy testing API requires modifying the user's model training script. You are advised to call it at the start and end of training, as well as between two steps. At the same time, 10 GB of memory needs to be reserved for the pressure testing API.
- HCCS link online detection (`detect_type="hccs"`) requires initializing the global communication domain before it can be called.
- The online accuracy detection API use case is not supported in scenarios where multiple training jobs are run on the same node, and scenarios with computing power partitioning are not supported by the joint tuning feature.
- Running online accuracy test cases using multithreading is not recommended.

## Example

```python
import torch
import torch_npu

# Custom exception for stress detection failure
class StressDetectionException(Exception):
    def __init__(self, error_code):
        super().__init__(f"Stress detection failed with error code: {error_code}")

# Simple example of model training
def train_model(model, dataloader, optimizer, loss_fn, num_epochs):
    for epoch in range(num_epochs):
        model.train()

        running_loss = 0.0
        for inputs, labels in dataloader:
            inputs, labels = inputs.to("npu"), labels.to("npu")

            # Clear gradients
            optimizer.zero_grad()

            # Forward pass
            outputs = model(inputs)
            loss = loss_fn(outputs, labels)

            # Backward pass and optimization
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        # Call hardware stress detection after each epoch
        stress_detect_result = torch_npu.npu.stress_detect()
        if stress_detect_result == 0:
            print(f"Epoch {epoch + 1}/{num_epochs}: Stress detection passed.")
        elif stress_detect_result == 1:
            print(f"Epoch {epoch + 1}/{num_epochs}: Stress detection failed.")
        else:
            # Raise an exception for any other non-zero result
            raise StressDetectionException(stress_detect_result)

        print(f"Epoch {epoch + 1} Loss: {running_loss/len(dataloader)}")

    print("Training complete.")

# Define a simple model
class SimpleModel(torch.nn.Module):
    def __init__(self):
        super(SimpleModel, self).__init__()
        self.fc = torch.nn.Linear(10, 1)

    def forward(self, x):
        return self.fc(x)

# Sample dataloader
dataloader = [ (torch.randn(32, 10), torch.randn(32, 1)) for _ in range(100) ]

# Create model and move it to Ascend device
model = SimpleModel().to("npu")
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
loss_fn = torch.nn.MSELoss()

# Train the model and call stress detection
try:
    train_model(model, dataloader, optimizer, loss_fn, num_epochs=10)
except StressDetectionException as e:
    print(f"Training halted due to: {e}")
    # Do something
```
