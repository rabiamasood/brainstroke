@echo off
REM Run AFTER train_ctp_all_folds.bat has finished (both need the GPU).
REM Trains the ISLES'22 MRI model (Dataset 3) on 5 folds, then segments the ISLES'24 follow-up MRI
REM with the frozen 5-fold ensemble, then evaluates and writes auto_lesion_volumes_isles22model.csv.
REM After a PC reset, double-click again: finished folds are skipped, an unfinished fold resumes.
set PY="C:\Program Files\Python39\python.exe"
set PATH=%PATH%;C:\Program Files\Python39\Scripts;%APPDATA%\Python\Python39\Scripts
set nnUNet_raw=D:\nnunet_workspace\nnUNet_raw
set nnUNet_preprocessed=D:\nnunet_workspace\nnUNet_preprocessed
set nnUNet_results=D:\nnunet_workspace\nnUNet_results
set nnUNet_n_proc_DA=12
set TR=nnUNetTrainer_100epochs_save2
set RES=%nnUNet_results%\Dataset003_ISLES22_DWIADC\%TR%__nnUNetPlans__3d_fullres
set TEST=D:\nnunet_workspace\ISLES24_followup_test

set TRDIR=%APPDATA%\Python\Python39\site-packages\nnunetv2\training\nnUNetTrainer
if not exist "%TRDIR%" set TRDIR=C:\Program Files\Python39\Lib\site-packages\nnunetv2\training\nnUNetTrainer
copy /Y "%~dp0nnUNetTrainer_100epochs_save2.py" "%TRDIR%\" >nul || (echo could not copy the trainer file & pause & exit /b 1)

if not exist "%nnUNet_preprocessed%\Dataset003_ISLES22_DWIADC\nnUNetPlans_3d_fullres" (
  echo ===== preprocessing ISLES'22 =====
  nnUNetv2_plan_and_preprocess -d 3 -c 3d_fullres -np 2 --verify_dataset_integrity
)

for %%f in (0 1 2 3 4) do (
  if exist "%RES%\fold_%%f\checkpoint_final.pth" (
    echo fold %%f already finished - skipping
  ) else (
    echo ===== training ISLES'22 fold %%f =====
    nnUNetv2_train 3 3d_fullres %%f -tr %TR% --c
    if not exist "%RES%\fold_%%f\checkpoint_final.pth" (
      echo fold %%f stopped before finishing - double-click this file again to continue
      pause
      exit /b 1
    )
  )
)

echo ===== frozen 5-fold model -> ISLES'24 follow-up MRI =====
nnUNetv2_predict -i "%TEST%\images" -o "%TEST%\pred" -d 3 -c 3d_fullres -tr %TR% -f 0 1 2 3 4
%PY% "%~dp0isles22_to_isles24_nnunet.py" evaluate --isles24 D:\Rabia_phd\train --nnunet D:\nnunet_workspace --out D:\Rabia_phd\outputs
pause
