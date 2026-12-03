# Preparing for the afternoon in Google Colab

This text can be sent to participants by e-mail two to three weeks before the course, so that
there is time to solve a failed test. Replace the items in angle brackets with the details of
your course, then send it.

---

**Subject:** Preparation for the ECPE training "RAG in power electronics manufacturing" on
<date>

Dear participant,

the morning of the course explains how language models, retrieval-augmented generation and
agents work. In the afternoon you run a small, complete engineering assistant step by step
yourself. You will not have to write code. Everything runs in Google Colab, a service that
gives you a rented computer in the browser, so nothing is installed on your laptop. Please check
two things before the course day; it takes about five minutes.

## What you need

- A laptop with a current browser (Chrome, Edge, Firefox or Safari) and its charger.
- A Google account. A private account works, and you can create one for the course at
  `accounts.google.com`. The free version of Colab is enough.
- Internet access that reaches `colab.research.google.com` and `github.com`. On the course
  day you can use the guest network of the venue: <network details>.

You do not need an API key before the course. You receive the course key in the room.

## The five-minute test

1. Open notebook 00 in Google Colab:
   <https://colab.research.google.com/github/SvMe95/ecpe-rag-training/blob/main/notebooks/00_setup_check.ipynb>
2. Sign in with your Google account at the top right.
3. Click into the first code cell (it starts with the line "Ask the computer that runs this
   notebook what it is") and press Shift+Enter. Colab warns that the notebook was not written
   by Google: choose *Run anyway*.
4. After a few seconds the cell prints five lines, the first of them
   `Runs in Google Colab: True`. You are prepared, and you can close the tab.

If the page does not open, the sign-in fails or the cell does not run, reply to this e-mail by
<deadline> and name the step. The usual cause is a company laptop or company network that
blocks Colab or the sign-in to a private Google account. A private laptop is the simplest way
out. If that is not possible, you can follow every step on the screen of the instructor and
read every result in the executed copies of the notebooks.

## What to bring

- The laptop from the test and its charger.
- Optional, for the last walkthrough: one public document from your field as a PDF, Word or
  Markdown file, for example a public datasheet or an application note. Colab and the model
  API are public cloud services, so please bring nothing confidential from your company.

## The key and the costs

The instructor hands out one API key for the whole group. You store it in the secret store of
Colab, where it is kept apart from the notebook; the first notebook explains the three clicks.
The key is used during the course only and switched off afterwards. The model calls of the
afternoon are paid from the budget of the course. Colab itself is free of charge.

## After the course

The course code stays online: <https://github.com/SvMe95/ecpe-rag-training>. The folder
`notebooks/with_outputs/` holds every notebook with all its outputs, for reading without
running anything. To keep working you have three options:

- **In Colab with your own key.** Store your own API key as the Colab secret `LLM_API_KEY`.
- **In Colab or on your computer without any key.** The offline mode runs every cell: a small
  local model embeds the texts, and a stand-in answers instead of the language model. Its
  answers are labelled `[OFFLINE STUB]`.
- **On your own computer**, as described below.

Kind regards,
<name of the instructor>

---

## Appendix: working on your own computer

The afternoon does not need this. It is the way to keep working after the course without
Colab, for example with a model endpoint of your company.

**What you need.** Windows 10 or 11, macOS 14 or later on Apple silicon, or Linux with glibc
2.28 or later; 8 GB RAM and 2 GB of free disk space. Administrator rights are not needed.

1. Install uv, the tool that installs Python and all packages into one folder.
   - Windows (PowerShell):
     `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`
   - macOS and Linux: `curl -LsSf https://astral.sh/uv/install.sh | sh`
   - Where installer scripts are blocked and Python is available:
     `python -m pip install --user uv`
2. Download the repository from GitHub (*Code*, then *Download ZIP*) and unpack it to a short
   local path, for example `C:\Training\ecpe-rag-training` or `~/training/ecpe-rag-training`.
   Avoid folders that OneDrive, iCloud or Dropbox synchronise.
3. Open a terminal in that folder and install everything:

   ```
   uv sync
   uv run python -m pe_rag.download_models
   ```

   The first command installs Python and the packages; the second downloads the local
   embedding model for the offline mode (about 90 MB).
4. For live answers, copy `.env.example` to `.env` and enter your API key in the line
   `LLM_API_KEY=`. Endpoint and model names then come from `course.env`. For another provider
   or a model in your own data centre, fill in the lines `LLM_BASE_URL=`, `LLM_MODEL=` and
   `EMBEDDING_MODEL=` as well: with the key, these are the four settings that select the model
   service. Without a key the notebooks ask for one in a hidden field; press Enter to work offline.
5. Start JupyterLab with `uv run jupyter lab`, open `notebooks/00_setup_check.ipynb` and choose
   *Run*, then *Run All Cells*. Every check prints `Checkpoint passed`.

| Problem | Solution |
|---|---|
| `uv` is not found | Open a new terminal window after the installation. On Windows, sign out and in again if needed. |
| Downloads fail with a certificate or proxy error | Your company network inspects encrypted traffic. Set the proxy address from your IT department, for example `$env:HTTPS_PROXY="http://proxy.example.com:8080"` in PowerShell or `export HTTPS_PROXY=http://proxy.example.com:8080` in Terminal, and set `UV_SYSTEM_CERTS=1` the same way. Then repeat step 3. |
| The model download in step 3 fails | Run the command again later; the download comes from Hugging Face. |
| JupyterLab does not open a browser | Copy the address that starts with `http://localhost:8888` from the terminal into your browser. |
| A check reports 401 | The endpoint did not accept the key: compare the line `LLM_API_KEY=` in `.env` with your key. |

Without a local installation, the folder `.devcontainer` starts the same environment in GitHub
Codespaces or any other devcontainer host.
