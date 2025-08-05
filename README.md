# Project Setup Guide

## 1. Create a Conda Environment (Python 3.10)

```bash
conda create -n myenv python=3.10
conda activate myenv
```

## 2. Install Dependencies

Make sure you have a `requirements.txt` file in your project directory. Then run:

```bash
pip install -r requirements.txt
```

> If `pip` is not available, install it using:
> 
> ```bash
> conda install pip
> ```

## 3. Set OpenAI API Key

Set your OpenAI API key as an environment variable named `OPENAI_API_KEY`.

### Linux / macOS

```bash
export OPENAI_API_KEY='your-api-key-here'
```

### Windows (Command Prompt)

```cmd
set OPENAI_API_KEY=your-api-key-here
```

### Windows (PowerShell)

```powershell
$env:OPENAI_API_KEY = "your-api-key-here"
```