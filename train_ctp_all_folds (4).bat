@echo off
REM Double-click to train all 5 CTP nnU-Net folds. After a PC reset, double-click again:
REM finished folds are skipped and an unfinished fold continues from its last checkpoint (every 2 epochs).
set PY="C:\Program Files\Python39\python.exe"
set PATH=%PATH%;C:\Program Files\Python39\Scripts;%APPDATA%\Python\Python39\Scripts
set nnUNet_raw=D:\nnunet_workspace\nnUNet_raw
set nnUNet_preprocessed=D:\nnunet_workspace\nnUNet_preprocessed
set nnUNet_results=D:\nnunet_workspace\nnUNet_results
set nnUNet_n_proc_DA=12
set TR=nnUNetTrainer_100epochs_save2
set RES=%nnUNet_results%\Dataset004_ISLES24_CTP\%TR%__nnUNetPlans__3d_fullres

REM install the trainer file into nnU-Net (safe to repeat)
set TRDIR=%APPDATA%\Python\Python39\site-packages\nnunetv2\training\nnUNetTrainer
if not exist "%TRDIR%" set TRDIR=C:\Program Files\Python39\Lib\site-packages\nnunetv2\training\nnUNetTrainer
if not exist "%TRDIR%" (echo nnU-Net folder not found & pause & exit /b 1)
copy /Y "%~dp0nnUNetTrainer_100epochs_save2.py" "%TRDIR%\" >nul || (echo could not copy the trainer file to %TRDIR% & pause & exit /b 1)
echo trainer installed in %TRDIR%

for %%f in (0 1 2 3 4) do (
  if exist "%RES%\fold_%%f\checkpoint_final.pth" (
    echo fold %%f already finished - skipping
  ) else (
    echo ===== training fold %%f  [%date% %time%] =====
    nnUNetv2_train 4 3d_fullres %%f -tr %TR% --c
    if not exist "%RES%\fold_%%f\checkpoint_final.pth" (
      echo fold %%f stopped before finishing - double-click this file again to continue
      pause
      exit /b 1
    )
  )
)

echo ===== all 5 folds done - collecting out-of-fold CTP predictions =====
%PY% "%~dp0ctp_nnunet.py" collect --isles24 D:\Rabia_phd\train --nnunet D:\nnunet_workspace --out D:\Rabia_phd\outputs --trainer %TR%
pause
