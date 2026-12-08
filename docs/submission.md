# Course requirements and submission notes

Project: **Perceptron-Based Text Classification for Detecting Clickbait Headlines**.
This document maps the supplied 2026/27 NLP rubric to the repository. It is a
preparation guide, not a claim that Classroom submission or instructor approval
has already occurred.

The implementation remains within perceptron-based text classification. The
evaluated texts are Webis news teasers, which can differ from article headlines;
this scope is explicit in the README and paper. Confirm this interpretation
with the instructor if the assigned topic specifically requires article-title
inputs. The supplied rubric recommends Kaggle/UCI but does not restrict data
sources to those sites.

## Evidence in the repository

| Requirement | Evidence |
|---|---|
| Title, institution, faculty, study level, course, professor, academic year and student names | [README](../README.md) |
| Dataset origin, objects, attributes, size, labels, license and preparation | [Dataset guide](../data/README.md), included compact CSVs, conversion script |
| Working assigned algorithm and reproducible use | NumPy perceptron in `src/perceptron.py`; fixed pipelines in `main.py`; executable research runner and saved-pipeline example in the methods guide |
| Choices explained and results discussed | [Methods and decisions](methodology.md), README score tables and paper |
| Efficiency and resource discussion | README: fit-time scope, 32-feature complexity and matrix storage; `results/metrics.json` |
| Organized code and verification | Shared pipelines in `src/`; automated `tests/`; README test instructions |
| Technical installation and component documentation | README and methods guide |
| IEEE document structure and references | [LaTeX source](paper.tex), compiled PDF; introduction, related work, methodology, results, conclusion and numbered references |
| Conclusions and distinct project work | Paper explains the implemented learner, bounded feature study, threshold comparison and casing audit, without claiming a new state of the art |

This mapping does not guarantee points. The instructor assesses whether the
implementation and presentation satisfy the rubric, including the demonstrated
understanding at the defence.

## Prepare the phase hand-in

1. Review the paper, verify the names and course information, and check that its
   figures and numbers agree with the checked-in results.
2. If executable code, data or experiment settings change, run
   `python scripts/run_research.py`, `python main.py`,
   `python scripts/verify_results.py`, and `python scripts/update_report.py`,
   then rebuild and inspect the PDF using the build guide. The verification
   includes the whole test suite. Submit results and prose from the same revision.
3. Include the source, `requirements.txt`, `tests/`, conversion script, the two
   Webis CSVs with `data/README.md`, results, and paper.
4. Attach the [GitHub repository](https://github.com/artongerguri/clickbait-perceptron)
   and upload the requested files to the correct GClassroom phase. A GitHub
   link alone does not replace the brief's source/result/dataset attachments.
   `.private/` is ignored and must not be relied on as public documentation.
5. Make any intended repository commits **before submitting that phase** and
   record the submitted revision and the Classroom receipt for your records.
   The supplied rule prohibits commits between each phase's submission and its
   defence. Resume commits only after that phase's defence.

The supplied final deadline is **13 December 2026, 23:59:59**. Follow the phase
instructions and timezone shown in GClassroom. This documentation revision
does not submit, commit, push, or rewrite the repository history.
