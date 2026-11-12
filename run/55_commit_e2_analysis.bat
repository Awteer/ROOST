@echo off
chcp 65001 >nul
rem ============================================================
rem  55_commit_e2_analysis.bat : E2 の解析スクリプト（2026-11-12 に追加した 4 本）を commit して push する
rem    追加するのは下の 5 ファイルだけ．ほかのファイル（変更ありと出ている既存の 3 本など）には触らない
rem ============================================================
cd /d "%~dp0.."
git add tools\e2_seminar.py tools\e2_unreachable.py tools\e2_search_progress.py tools\e2_ncr_features.py run\55_commit_e2_analysis.bat || goto :err
git commit -m "E2: seminar tables/figures, unreachable customers, search progress, NCR candidate features (seeds 1-2)" -m "Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>" -m "Claude-Session: https://claude.ai/code/session_01RavE5XKBxoND3aRSm3mgva" || goto :err
git push || goto :err
echo.
echo 完了：commit と push が終わった．
pause
exit /b 0
:err
echo.
echo エラー：途中で失敗した（上のメッセージを確認）．
pause
exit /b 1
