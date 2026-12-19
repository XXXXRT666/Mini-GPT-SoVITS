@echo off
rem Starts Mini-GPT-SoVITS with its web page at http://127.0.0.1:8000/.
rem MODEL may name XXXXRT/GPT-SoVITS-v2Pro, -v2ProPlus, -v5turbo or -v5dev, or a directory made by convert.
rem Further options follow on the command line, for example: run.bat --port 9000
setlocal
set "MODEL=XXXXRT/GPT-SoVITS-v2ProPlus"
rem HUB is where models are downloaded from: modelscope or huggingface. The shared models ship for modelscope.
set "HUB=modelscope"
set "ROOT=%~dp0"
rem TorchCodec finds FFmpeg's DLLs beside the ffmpeg.exe on PATH.
set "PATH=%ROOT%ffmpeg\bin;%PATH%"
rem The shared models ship in this ModelScope cache; SoVITS models are downloaded into these caches on first use.
set "MODELSCOPE_CACHE=%ROOT%cache\modelscope"
set "HF_HOME=%ROOT%cache\huggingface"
"%ROOT%python\python.exe" -I -m mini_gpt_sovits --hub "%HUB%" --model "%MODEL%" --webui %*
if errorlevel 1 pause
