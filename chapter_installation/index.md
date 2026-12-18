# Installation
:label:`chap_installation`

In order to get up and running,
we will need an environment for running Python,
the Jupyter Notebook, the relevant libraries,
and the code needed to run the book itself.

## Installing Miniconda

Your simplest option is to install
[Miniconda](https://conda.io/en/latest/miniconda.html).
Note that the Python 3.x version is required.
You can skip the following steps
if your machine already has conda installed.

Visit the Miniconda website and determine
the appropriate version for your system
based on your Python 3.x version and machine architecture.
Suppose that your Python version is 3.9
(our tested version).
If you are using macOS,
you would download the bash script
whose name contains the strings "MacOSX",
navigate to the download location,
and execute the installation as follows
(taking Intel Macs as an example):

```bash
# The file name is subject to changes
sh Miniconda3-py39_4.12.0-MacOSX-x86_64.sh -b
```


A Linux user
would download the file
whose name contains the strings "Linux"
and execute the following at the download location:

```bash
# The file name is subject to changes
sh Miniconda3-py39_4.12.0-Linux-x86_64.sh -b
```


A Windows user would download and install Miniconda by following its [online instructions](https://conda.io/en/latest/miniconda.html).
On Windows, you may search for `cmd` to open the Command Prompt (command-line interpreter) for running commands.

Next, initialize the shell so we can run `conda` directly.

```bash
~/miniconda3/bin/conda init
```


Then close and reopen your current shell.
You should be able to create
a new environment as follows:

```bash
conda create --name d2l python=3.9 -y
```


Now we can activate the `d2l` environment:

```bash
conda activate d2l
```


## Installing PyTorch and the `d2l` Package

Before installing PyTorch,
please first check whether or not
you have proper GPUs on your machine
(the GPUs that power the display
on a standard laptop are not relevant for our purposes).
For example,
if your computer has NVIDIA GPUs and has installed [CUDA](https://developer.nvidia.com/cuda-downloads),
then you are all set.
If your machine does not house any GPU,
there is no need to worry just yet.
Your CPU provides more than enough horsepower
to get you through the first few chapters.
Just remember that you will want to access GPUs
before running larger models.

You can install PyTorch (the specified versions are tested at the time of writing) with either CPU or GPU support as follows:

```bash
pip install torch==2.0.0 torchvision==0.15.1
```

The local `d2l` package contains the functions and classes used in this
edition, including the PyTorch recommender systems examples.
From the root of this repository, run:

```bash
python -m pip install -e .
```


## Running the Code

The chapter files are Markdown notebooks. The `d2l-notedown` reader
requires the classic Jupyter Notebook interface. Install it and start
Jupyter from the repository root:

```bash
pip install "notebook<7" d2l-notedown
jupyter notebook --NotebookApp.contents_manager_class=notedown.NotedownContentsManager
```


At this point, you can open http://localhost:8888
(it may have already opened automatically) in your web browser.
Open a chapter's `.md` file to run its code cells.
Whenever you open a new command line window,
you will need to execute `conda activate d2l`
to activate the runtime environment
before running the D2L notebooks,
or updating your packages
(either the deep learning framework
or the `d2l` package).
To exit the environment,
run `conda deactivate`.

[Discussions](https://discuss.d2l.ai/t/24)
