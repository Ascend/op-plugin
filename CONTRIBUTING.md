# OpPlugin Contribution Guide

Thank you for considering contributing to OpPlugin! We welcome all forms of contributions, including bug fixes, feature enhancements, and documentation improvements. Whether you are an experienced developer or participating in an open source project for the first time, your help is greatly appreciated.

## Project Introduction

OpPlugin is the operator plugin for TorchNPU. It provides developers using the PyTorch framework with convenient NPU operator library invocation capabilities. This project aims to provide TorchNPU with the operator adaptation files required for running.

### Project Architecture

```sh
op-plugin
├── ci/                            # CI build scripts
│── docs/                          # Project documentation
├── op_plugin/                     # Core operator plugin implementation
│   ├── ops/                       # Operator implementation
│   │   ├── aclops/                # ACL operator kernel implementation
│   │   ├── atb/                   # ATB operator implementation
│   │   └── opapi/                 # OpAPI operator encapsulation
│   ├── python/                    # Python interfaces
│   ├── config/                    # Operator configuration
│   ├── utils/                     # Utility classes
│   └── third_party/               # Third-party dependencies
├── examples/                      # Sample code
│   ├── aclnn_extension/           # ACLNN extension samples
│   ├── cpp_extension/             # C++ extension samples
│   └── framwork_cpp_extension/    # Framework C++ extension samples
├── torchnpugen/                   # Code generation tool
│   ├── struct/                    # Data structure generation
│   ├── api/                       # API generation
│   └── templates/                 # Code templates
└── test/                          # Test cases
```

### Core Module Description

| Module | Description |
|------|------|
| `op_plugin/ops/aclops` | ACL operator kernel implementation: low-level operator implementation based on AscendCL |
| `op_plugin/ops/atb` | ATB operator implementation: Transformer acceleration library operator encapsulation |
| `op_plugin/ops/opapi` | OpAPI operator encapsulation: PyTorch operator interface adaptation layer |
| `op_plugin/config` | Operator configuration: derivatives.yaml defines operator differentiation rules |
| `torchnpugen` | Code generation tool: automatically generates operator adaptation code |
| `test/test_base_ops` | Operator tests: functional verification covering all operators |

## Contribution Methods

We look forward to your participation! Every contribution is an important force driving OpPlugin forward:

- **Report issues**: Report bugs or submit feature suggestions to help us discover and solve problems
- **Contribute code**: Submit code fixes or new feature implementations to directly participate in project development
- **Improve documentation**: Improve documentation or supplement missing content to enhance project readability
- **Review code**: Review pull requests to help improve code quality
- **Share and promote**: Share the project on blogs and social media, and star the repository ⭐

## Contribution Scenarios

This project warmly welcomes all forms of contributions, and we look forward to your participation!

### 1. Requirements and Feature Suggestions

If you have suggestions for new features or performance optimization ideas, we warmly invite you to submit an issue and discuss it in depth with the community.

**Issue type**: Requirement/feature suggestion

**Content to include**:

- **Feature background**: What problem the feature solves and what value it brings to users
- **Feature description**: Describe the suggested feature in detail
- **Design solution**: Technical approach, key module design, and upstream/downstream component relationships
- **Expected benefits**: Feature objectives, performance metrics, and precision performance

### 2. Bug Reporting and Fixing

If you discover bugs or documentation issues, we sincerely welcome your feedback and fix suggestions.

**Bug report format**:

- **Environment information**: OpPlugin version, TorchNPU version, Python version, CANN version, and so on
- **Problem description**: Add labels so that the issue is highlighted on the issue dashboard
- **Reproduction steps**: Describe how to reproduce the problem in as much detail as possible
- **Expected behavior**: Describe the behavior you expected
- **Special notes for reviewers**: Any special circumstances

**Fix workflow**:

1. Find the corresponding bug description in the issue
2. Comment `/assign` to claim the task
3. Create a branch for the fix
4. Submit a pull request

### 3. Helping with Community Building

If you are able to solve problems raised by others, we warmly look forward to you sharing your solution in the issue.

## Contribution Workflow

### Contributor License Agreement

Before you submit code to the OpPlugin community for the first time, you need to sign the CLA.

For individual contributors, refer to the [ICLA online documentation](https://www.mindspore.cn/icla) for details.

### Development and Testing

1. **Fork the repository**: Click the "Fork" button in the upper right corner of the repository on GitCode to clone the repository to your personal account

2. **Clone it locally**:

    ```bash
    git clone https://gitcode.com/<your-username>/op-plugin.git
    cd op-plugin
    ```

3. **Create a development branch**:

    ```bash
    git checkout -b {new_branch_name} origin/master
    ```

4. **Develop code**: Follow the **[Coding Standards](#coding-standards)**

5. **Test code**: Run tests to ensure that the code works properly

6. **Gate checks**: Run CI checks to ensure that the code passes compilation, static checks, and UT tests

7. **Submit a pull request**: Submit a PR and wait for code review

8. **Community review**: If updates to patches, header file macros, or API interfaces are involved, submit the changes for community review

### Code Merge Review Requirements

The following types of modifications require community review:

- **Patch replacement**: Patch replacement of PyTorch native interfaces
- **Header file macro updates**: Adding or modifying macro definitions
- **API interface changes**: Adding, modifying, or deleting public APIs
- **Core component changes**: Modifications to core modules such as memory management and device management

**Constraints on new computation APIs**:

For new computation APIs, the submitter must additionally provide precision test results to ensure that the calculation precision of the new API meets requirements. The precision tests should include:

- Comparison results against PyTorch CPU/GPU backends
- Error range statistics (maximum error, average error, root mean square error, and so on)
- Verification in typical scenarios (such as actual performance in neural network models)

### Acceptance Criteria

#### API Functional Criteria

- **Full input parameter coverage**: All input parameter types must be covered, including required parameters, optional parameters, and default value scenarios
- **Test methods**: Cover normal and abnormal parameter passing scenarios through test methods such as equivalence class partitioning and boundary value analysis
- **Exception handling**: Verify that the error messages in exception scenarios are accurate and user-friendly

#### API Precision Criteria

- **Number of test cases**: Generalize 100 to 200 test cases for each dtype
- **Operator coverage**: Generate test cases for forward operators and backward operators as two APIs respectively
- **Precision threshold**: The calculation result error must be within the allowed range to ensure consistency with CPU/GPU results

### Development Deliverables

Operator adaptation development requires the following deliverables:

| Deliverable | Description |
|--------|------|
| **YAML configuration** | Declare the operator version, schema, and adaptation method in `op_plugin_functions.yaml` |
| **Forward and backward binding configuration** | Configure the forward and backward binding relationship of the operator in `derivatives.yaml` (only for operators that require forward and backward binding) |
| **Operator adaptation code** | Implement the operator interface in the `op_plugin/ops/opapi/` or `op_plugin/ops/aclops/` directory |
| **Unit test cases** | Write functional tests and precision tests in the `test/test_base_ops/` directory |
| **Interface documentation** | Update the public operator interface documentation (auto-generated or manually supplemented) |

## Coding Standards

Follow these styles to make OpPlugin easy to develop, review, and maintain.

### Coding Guidelines

- **Python**: It is recommended that you use the [PEP 8 coding style](https://pep8.org/)
- **C++**: It is recommended that you use the [Google C++ Style Guide](http://google.github.io/styleguide/cppguide.html)

You can use the following tools to check code format: [CppLint](https://github.com/cpplint/cpplint), [CppCheck](http://cppcheck.sourceforge.net/), and [pylint](https://pylint.org/)

### Unit Test Guidelines

- **Python**: It is recommended that you use [pytest](http://pytest.org/en/latest/)
- **C++**: It is recommended that you use [Googletest Primer](https://github.com/google/googletest/blob/master/docs/primer.md)

The design intent of a test case should be reflected through its comment name.

### Refactoring Guidelines

We encourage developers to refactor code to eliminate code smells. All code should conform to the coding style and test style requirements.

## Static Code Checks (pre-commit)

This project uses [pre-commit](https://pre-commit.com/) to automatically perform static checks and style fixes before code is committed, ensuring code quality consistency.

### Installation

```bash
# Install the pre-commit tool
pip install pre-commit

# Register Git hooks in the repository root directory
pre-commit install
```

### Usage

```bash
# Run checks on all staged files (automatically triggered on commit)
git commit -m "your message"

# Check only the modified files currently in the working directory
pre-commit run

# Manually run a complete check on all files
pre-commit run --all-files

# Manually specify a check tool to run. The hook IDs in the following commands can be found in .pre-commit-config.yaml.
pre-commit run <hook-id>

# Automatically fix code style (only runs hooks with auto-fix capability)
pre-commit run ruff-check
pre-commit run ruff-format
pre-commit run clang-format
```

> Some hooks (such as `ruff-format` and `clang-format`) modify files directly. After fixing, run `git add` again before committing.

### Integrated Static Check Tools

| Tool | Version | Scope | Description |
|------|------|----------|----------|
| [trailing-whitespace](https://gitcode.com/pre-commit/pre-commit-hooks) | v4.6.0 | All files | Removes trailing whitespace characters |
| [end-of-file-fixer](https://gitcode.com/pre-commit/pre-commit-hooks) | v4.6.0 | All files | Ensures that files end with a newline |
| [check-yaml](https://gitcode.com/pre-commit/pre-commit-hooks) | v4.6.0 | YAML files | Validates YAML syntax |
| [check-added-large-files](https://gitcode.com/pre-commit/pre-commit-hooks) | v4.6.0 | All files | Prevents committing oversized files |
| [check-merge-conflict](https://gitcode.com/pre-commit/pre-commit-hooks) | v4.6.0 | All files | Detects unresolved merge conflict markers |
| [detect-private-key](https://gitcode.com/pre-commit/pre-commit-hooks) | v4.6.0 | All files | Detects leakage of sensitive information such as private keys |
| [check-json](https://gitcode.com/pre-commit/pre-commit-hooks) | v4.6.0 | JSON files | Validates JSON syntax |
| [ruff-check](https://gitcode.com/gh_mirrors/ru/ruff-pre-commit) | v0.14.14 | Python files | Performs Python lint checks and automatically fixes fixable issues |
| [ruff-format](https://gitcode.com/gh_mirrors/ru/ruff-pre-commit) | v0.14.14 | Python files | Formats Python code (replaces black) |
| [codespell](https://gitcode.com/gh_mirrors/co/codespell) | v2.4.1 | Non-code files | Checks for spelling errors (skips source files such as .py/.cpp/.h) |
| [pylint](https://gitcode.com/gh_mirrors/pyl/pylint) | v4.0.5 | Python files | Performs in-depth Python code quality checks |
| [bandit](https://gitcode.com/gh_mirrors/ba/bandit) | v1.9.4 | Python files | Performs static scanning for Python security vulnerabilities |
| [typos](https://gitcode.com/gh_mirrors/ty/typos) | v1.32.0 | All files | Performs fast spelling error detection (based on Rust) |
| [clang-format](https://gitcode.com/pre-commit-clang/mirrors-clang-format) | v18.1.8 | C/C++ files | Formats C/C++ code, reads the `.clang-format` configuration |

## Practical Guide

### Environment Setup and Compilation

**Build and compile**:

```bash
# Install dependencies and compile
bash ci/build.sh

# Or compile manually with CMake
mkdir build && cd build
cmake ..
make -j$(nproc)
```

### PR Merge Requirements

**Merge checklist** (for detailed requirements, refer to the [PR template](./.gitcode/PULL_REQUEST_TEMPLATE.md)):

- [ ] Code compilation passes
- [ ] Static checks pass (CppLint, CppCheck, and so on)
- [ ] UT test cases pass
- [ ] Code style conforms to standards (PEP 8, Google C++ Style)
- [ ] Commit messages conform to Conventional Commits
- [ ] PR titles correctly use type labels (feat, fix, refactor, docs, test, and so on)
- [ ] Code comments are complete, and error logs are recorded correctly
- [ ] Return values and null pointers are validated in the code implementation
- [ ] Precision test results are provided for new computation APIs

### Functional Verification Guide

**Test case locations**:

- `test/test_base_ops/` - Basic operator functional tests
- `test/core_tests/` - Core functional tests

**Run tests**:

```bash
# Install test dependencies
pip3 install -r test/requirements.txt

# Run a single test file
python test/test_base_ops/test_add.py

# Or use run_test.py
python test/run_test.py -i test_add
```

### Gate Exception Handling

Gate exceptions mainly include the following types. Resolve them according to the relevant prompts:

- **Compilation exceptions**: Check the cause of the code compilation failure and recompile after resolving the problem
- **Static check exceptions**: Locate and resolve the problems in the code according to the prompts (such as code style and potential bugs)
- **UT test failures**: Locate the failing test cases according to the prompts and check the causes

## Submitting a Pull Request

1. **Push the code to the remote repository**:

    ```bash
    git add .
    git status
    git commit -m "Your commit title"
    git commit -s --amend  # Add a detailed description
    git push origin {new_branch_name}
    ```

2. **Create a pull request**

Create a pull request on GitCode and complete it according to the [PR template](./.gitcode/PULL_REQUEST_TEMPLATE.md):

- Merge source
- Modification solution
- Documentation changes
- Interface changes
- Functional verification
- Checklist

After confirming that the information is complete and accurate, submit the pull request and wait for code review.

## Community Guidelines

### Code of Conduct

We are committed to providing a friendly, safe, and inclusive environment for all participants:

- **Respect differences**: Respect different opinions and experiences, and embrace cultural diversity
- **Be open-minded**: Accept constructive criticism and keep learning and improving
- **Focus on contribution**: Focus on what is best for the community and drive the project forward
- **Show empathy**: Show empathy for other community members and help each other

### Communication Channels

We provide multiple communication channels for you to participate in community interaction:

- **[Issues](https://gitcode.com/Ascend/op-plugin/issues)**: For reporting bugs and proposing feature suggestions
- **[Pull Requests](https://gitcode.com/Ascend/op-plugin/pulls)**: For code review and discussion

### Q&A

We warmly welcome every developer to actively participate in community discussions! We look forward to growing together with you:

- **Found an unsolved problem**: Welcome to comment in the issue and present your solution
- **Encountered a problem that has not been handled for a long time**: It is recommended that you perform a preliminary check before solving it to avoid duplicate work
- **Successfully solved a problem you reported**: Share your solution so that the community can learn and improve together

If you have any questions, feel free to discuss them in the community. We look forward to your great contributions!
