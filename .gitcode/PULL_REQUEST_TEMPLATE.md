<!--
PR description template update date: 20261217
-->

# [Merge Source]

> <font color="red">**If there is a community issue, associate the issue link**</font>\
> <font color="red">**Do not include internal process information (requirement links, problem tickets, internal issues, and so on)**</font>

- [ ] Requirement
- [ ] Problem ticket
- [ ] Issue/ticket
- [ ] Refactoring and optimization
- [ ] Documentation update

# [Modification Solution]

> Describe the specific implementation of the modification and the components that interact with each other. You can list them as 1, 2, 3, ...\
> For requirement or refactoring PRs, supplement the detailed design document (describing upstream/downstream component relationships, sequence diagrams, class diagrams, DFX capabilities, and so on)

# [Documentation Changes]

> Confirm whether documentation changes are involved. If so, reflect them in the PR and briefly describe the modifications. If not, fill in "Not involved".

# [Interface Changes]

> Confirm whether cross-repository or customer-facing interface changes are involved. If so, describe the interfaces and the corresponding changes in detail, and reflect them in the documentation. If not, fill in "Not involved".

# [Functional Verification]

> Describe the test scenarios and test methods. If the test method differs from regular unit tests, describe your test steps in detail.\
> Whether the added/changed content has been added/adapted with UT test cases, and supplement the test self-verification screenshots.\
> <font color="red">**For changes involving computation APIs, supplement the precision, memory, and basic performance test verification results in the following table (ensuring no degradation). For items not involved, mark "Not involved" and explain the reason.**</font>

| Verification Category | Verification Item | Involved | Verification Method/Scenario | Verification Result (with data or screenshots) | Conclusion |
| --- | --- | --- | --- | --- | --- |
| Precision | Calculation precision comparison (benchmarked against CPU/reference implementation, including boundary values and special values) | [ ] Yes [ ] No | | | [ ] No degradation |
| Precision | Error range of mixed precision/low precision (fp16, bf16, and so on) | [ ] Yes [ ] No | | | [ ] No degradation |
| Memory | Peak memory/device memory usage, whether extra copies or leaks are introduced | [ ] Yes [ ] No | | | [ ] No degradation |
| Basic performance | Latency/throughput under typical shapes, compared with the baseline | [ ] Yes [ ] No | | | [ ] No degradation |
| Basic performance | Performance regression for large/small shapes and extreme scenarios | [ ] Yes [ ] No | | | [ ] No degradation |

> Note: The verification results in the table above must include specific data or screenshots. Before marking "No degradation", compare with the baseline before the merge to confirm.

# [Compatibility Description]

> <font color="red">**For added/adapted interfaces, describe the targeted adaptation status such as hardware generation and CANN version compatibility item by item. For items not involved, select "Not involved" and explain the reason.**</font>

| Compatibility Item | Involved | Adaptation Description (scope/supporting version/verification status) |
| --- | --- | --- |
| Hardware generation adaptation (such as different Ascend chip generations) | [ ] Yes [ ] No | |
| CANN version support (minimum/maximum supported versions and compatibility strategy) | [ ] Yes [ ] No | |
| Dependency interface/operator version adaptation (such as aclnn interface compatibility) | [ ] Yes [ ] No | |
| Other compatibility constraints | [ ] Yes [ ] No | |

# [Checklist]

> The PR submitter must perform a full self-check on the following checklist items. For items that pass or are not involved, change [ ] to [x].

- [ ] Code comments are complete, and error logs are recorded correctly
- [ ] Return values and null pointers are validated in the code implementation
- [ ] PR titles correctly use type labels, such as feat, fix, refactor, docs, test, and so on
- [ ] The PR continuous integration (CI) pipeline passes, and code checks are normal
