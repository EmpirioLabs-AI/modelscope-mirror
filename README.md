# ModelScope mirror

Keeps the open models, datasets and in-browser demos that [EmpirioLabs AI](https://empiriolabs.ai) publishes on
[Hugging Face](https://huggingface.co/empiriolabsai) available on [ModelScope](https://www.modelscope.cn/profile/empiriolabs),
file for file.

## What is copied

Every public model and dataset of the `empiriolabsai` organization on Hugging Face that states a license on its card
is copied to a repository of the same name under `empiriolabs` on ModelScope. Each file on ModelScope has the same
SHA-256 as on Hugging Face, and a file removed from Hugging Face is removed from ModelScope. A gated repository is
copied gated, with the same approval mode. Each static Space becomes a static Studio of the same name, with the same
files and a card written in ModelScope's format. A repository whose card is tagged `mirror` holds another
project's model unchanged and is not copied. The copies are checked every six hours.

Hugging Face is the source: model cards, issues and discussions live there.

## Copies

<!-- mirror:start -->
| Hugging Face | ModelScope | Revision |
|---|---|---|
| [empiriolabsai/aplomb-2-decision-index](https://huggingface.co/datasets/empiriolabsai/aplomb-2-decision-index) | [empiriolabs/aplomb-2-decision-index](https://www.modelscope.cn/datasets/empiriolabs/aplomb-2-decision-index) | `2fcf74c048a9` |
| [empiriolabsai/aplomb-2-large-decision-index](https://huggingface.co/datasets/empiriolabsai/aplomb-2-large-decision-index) | [empiriolabs/aplomb-2-large-decision-index](https://www.modelscope.cn/datasets/empiriolabs/aplomb-2-large-decision-index) | `a49128e7aa84` |
| [empiriolabsai/decision-index-results-aplomb-1](https://huggingface.co/datasets/empiriolabsai/decision-index-results-aplomb-1) | [empiriolabs/decision-index-results-aplomb-1](https://www.modelscope.cn/datasets/empiriolabs/decision-index-results-aplomb-1) | `757b388ac227` |
| [empiriolabsai/ai-image-detector](https://huggingface.co/empiriolabsai/ai-image-detector) | [empiriolabs/ai-image-detector](https://www.modelscope.cn/models/empiriolabs/ai-image-detector) | `d60fa17e286a` |
| [empiriolabsai/aplomb-1](https://huggingface.co/empiriolabsai/aplomb-1) | [empiriolabs/aplomb-1](https://www.modelscope.cn/models/empiriolabs/aplomb-1) (gated) | `1225d382f51a` |
| [empiriolabsai/aplomb-2](https://huggingface.co/empiriolabsai/aplomb-2) | [empiriolabs/aplomb-2](https://www.modelscope.cn/models/empiriolabs/aplomb-2) | `7fd771706f65` |
| [empiriolabsai/aplomb-2-large](https://huggingface.co/empiriolabsai/aplomb-2-large) | [empiriolabs/aplomb-2-large](https://www.modelscope.cn/models/empiriolabs/aplomb-2-large) | `164b15a5188b` |
| [empiriolabsai/canora-dutch](https://huggingface.co/empiriolabsai/canora-dutch) | [empiriolabs/canora-dutch](https://www.modelscope.cn/models/empiriolabs/canora-dutch) | `4a4920ea737f` |
| [empiriolabsai/canora-french](https://huggingface.co/empiriolabsai/canora-french) | [empiriolabs/canora-french](https://www.modelscope.cn/models/empiriolabs/canora-french) | `ad819cc01178` |
| [empiriolabsai/canora-german](https://huggingface.co/empiriolabsai/canora-german) | [empiriolabs/canora-german](https://www.modelscope.cn/models/empiriolabs/canora-german) | `eae7fd96ecb3` |
| [empiriolabsai/canora-italian](https://huggingface.co/empiriolabsai/canora-italian) | [empiriolabs/canora-italian](https://www.modelscope.cn/models/empiriolabs/canora-italian) | `0f2f34378ff3` |
| [empiriolabsai/canora-korean](https://huggingface.co/empiriolabsai/canora-korean) | [empiriolabs/canora-korean](https://www.modelscope.cn/models/empiriolabs/canora-korean) | `ad11531a6836` |
| [empiriolabsai/canora-norwegian](https://huggingface.co/empiriolabsai/canora-norwegian) | [empiriolabs/canora-norwegian](https://www.modelscope.cn/models/empiriolabs/canora-norwegian) | `1beb26bfd5ed` |
| [empiriolabsai/canora-polish](https://huggingface.co/empiriolabsai/canora-polish) | [empiriolabs/canora-polish](https://www.modelscope.cn/models/empiriolabs/canora-polish) | `63cffee2f1f0` |
| [empiriolabsai/canora-portuguese](https://huggingface.co/empiriolabsai/canora-portuguese) | [empiriolabs/canora-portuguese](https://www.modelscope.cn/models/empiriolabs/canora-portuguese) | `31b9c7c904c1` |
| [empiriolabsai/canora-russian](https://huggingface.co/empiriolabsai/canora-russian) | [empiriolabs/canora-russian](https://www.modelscope.cn/models/empiriolabs/canora-russian) | `a94b594fce2b` |
| [empiriolabsai/canora-spanish](https://huggingface.co/empiriolabsai/canora-spanish) | [empiriolabs/canora-spanish](https://www.modelscope.cn/models/empiriolabs/canora-spanish) | `37d88fb270e7` |
| [empiriolabsai/canora-turkish](https://huggingface.co/empiriolabsai/canora-turkish) | [empiriolabs/canora-turkish](https://www.modelscope.cn/models/empiriolabs/canora-turkish) | `26d21703451b` |
| [empiriolabsai/code-language-id](https://huggingface.co/empiriolabsai/code-language-id) | [empiriolabs/code-language-id](https://www.modelscope.cn/models/empiriolabs/code-language-id) | `d47455d536ff` |
| [empiriolabsai/finance-sentiment](https://huggingface.co/empiriolabsai/finance-sentiment) | [empiriolabs/finance-sentiment](https://www.modelscope.cn/models/empiriolabs/finance-sentiment) | `3a8b18872151` |
| [empiriolabsai/punctuation-restoration](https://huggingface.co/empiriolabsai/punctuation-restoration) | [empiriolabs/punctuation-restoration](https://www.modelscope.cn/models/empiriolabs/punctuation-restoration) | `554a398bc0d2` |
| [empiriolabsai/speaker-age](https://huggingface.co/empiriolabsai/speaker-age) | [empiriolabs/speaker-age](https://www.modelscope.cn/models/empiriolabs/speaker-age) | `ce82c3d204c6` |
| [empiriolabsai/speaker-gender](https://huggingface.co/empiriolabsai/speaker-gender) | [empiriolabs/speaker-gender](https://www.modelscope.cn/models/empiriolabs/speaker-gender) | `ba8aead476ae` |
| [empiriolabsai/spoken-language-id](https://huggingface.co/empiriolabsai/spoken-language-id) | [empiriolabs/spoken-language-id](https://www.modelscope.cn/models/empiriolabs/spoken-language-id) | `2a55b2ef340f` |
| [empiriolabsai/text-language-id](https://huggingface.co/empiriolabsai/text-language-id) | [empiriolabs/text-language-id](https://www.modelscope.cn/models/empiriolabs/text-language-id) | `a11d99f913f8` |
| [empiriolabsai/toxicity-guard](https://huggingface.co/empiriolabsai/toxicity-guard) | [empiriolabs/toxicity-guard](https://www.modelscope.cn/models/empiriolabs/toxicity-guard) | `63b07afba4c6` |
| [empiriolabsai/canora-text-to-speech](https://huggingface.co/spaces/empiriolabsai/canora-text-to-speech) | [empiriolabs/canora-text-to-speech](https://www.modelscope.cn/studios/empiriolabs/canora-text-to-speech) | `6a813523e3a3` |
| [empiriolabsai/speech-and-text-classifiers](https://huggingface.co/spaces/empiriolabsai/speech-and-text-classifiers) | [empiriolabs/speech-and-text-classifiers](https://www.modelscope.cn/studios/empiriolabs/speech-and-text-classifiers) | `db3ef241a809` |
| [empiriolabsai/vision-models](https://huggingface.co/spaces/empiriolabsai/vision-models) | [empiriolabs/vision-models](https://www.modelscope.cn/studios/empiriolabs/vision-models) | `c0f2010f96d0` |

Not copied: `models/Gemma-4-26B-A4B-NVFP4`, a copy of another project's model (its card is tagged mirror); `models/Muse-Glimmer-1.5-30B-NVFP4`, a copy of another project's model (its card is tagged mirror); `models/Muse-Glimmer-1.5-30B-NVFP4-assistant`, a copy of another project's model (its card is tagged mirror); `models/Muse-Glimmer-30B`, a copy of another project's model (its card is tagged mirror); `models/Muse-Glimmer-30B-assistant`, a copy of another project's model (its card is tagged mirror); `models/Muse-Glimmer-NVFP4`, no license on its Hugging Face card; `models/Qwen3.5-4B`, a copy of another project's model (its card is tagged mirror); `models/Qwen3.5-9B`, a copy of another project's model (its card is tagged mirror); `models/Qwen3.6-35B-A3B-Escha-W2`, a copy of another project's model (its card is tagged mirror); `models/Qwen3.8-27B-NVFP4`, a copy of another project's model (its card is tagged mirror); `models/Qwen4-35B-A3B-NVFP4`, a copy of another project's model (its card is tagged mirror); `models/escha-runtime-qwen3moe`, a copy of another project's model (its card is tagged mirror); `models/gemma-4-26B-A4B-it-assistant`, a copy of another project's model (its card is tagged mirror).
<!-- mirror:end -->

## License

The code in this repository is available under the [MIT License](LICENSE). Each model and dataset keeps the license
stated on its card.
