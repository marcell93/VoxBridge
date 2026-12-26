"""Windows desktop notification when local Scratch training stops."""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def summary_from_metrics(path: Path) -> str:
    if not path.is_file():
        return "No metrics.json yet."
    try:
        metrics = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return "Could not read metrics.json."
    history = metrics.get("history") or []
    if history:
        last = history[-1]
        return (
            f"phase={last.get('phase')} epoch={last.get('epoch')} "
            f"WER={last.get('wer_pct')}% CER={last.get('cer_pct')}%"
        )
    return f"phase_index={metrics.get('phase_index')} epoch={metrics.get('epoch')}"


def notify_training_finished(output_dir: Path, *, reason: str = "stopped") -> None:
    """Show a Windows toast (or tray balloon) and write training-finished.txt."""
    if sys.platform != "win32":
        return
    output_dir = output_dir.resolve()
    metrics_path = output_dir / "metrics.json"
    summary = summary_from_metrics(metrics_path)
    title = "VoxBridge: Scratch training finished"
    body = f"{reason}: {summary}\n{output_dir}"
    stamp = output_dir / "training-finished.txt"
    try:
        stamp.write_text(
            f"finished_utc={datetime.now(timezone.utc).isoformat()}\nreason={reason}\n{body}\n",
            encoding="utf-8",
        )
    except OSError:
        pass
    _show_windows_toast(title, body)


def _escape_ps(text: str) -> str:
    return text.replace("'", "''")


def _show_windows_toast(title: str, body: str) -> None:
    safe_title = _escape_ps(title)
    safe_body = _escape_ps(body)
    script = f"""
$ErrorActionPreference = 'SilentlyContinue'
function Show-ScratchToast {{
    param([string]$Title, [string]$Body)
    try {{
        [Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] | Out-Null
        [Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom.XmlDocument, ContentType = WindowsRuntime] | Out-Null
        $t = [System.Security.SecurityElement]::Escape($Title)
        $b = [System.Security.SecurityElement]::Escape($Body)
        $xml = @"
<toast duration="long">
  <visual>
    <binding template="ToastGeneric">
      <text>$t</text>
      <text>$b</text>
    </binding>
  </visual>
  <audio src="ms-winsoundevent:Notification.Reminder" />
</toast>
"@
        $doc = New-Object Windows.Data.Xml.Dom.XmlDocument
        $doc.LoadXml($xml)
        $toast = [Windows.UI.Notifications.ToastNotification]::new($doc)
        [Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier('Microsoft.Windows.Shell.RunDialog').Show($toast) | Out-Null
    }} catch {{
        Add-Type -AssemblyName System.Windows.Forms
        Add-Type -AssemblyName System.Drawing
        $icon = New-Object System.Windows.Forms.NotifyIcon
        $icon.Icon = [System.Drawing.SystemIcons]::Information
        $icon.Visible = $true
        $icon.ShowBalloonTip(20000, $Title, $Body, [System.Windows.Forms.ToolTipIcon]::Info)
        Start-Sleep -Seconds 2
        $icon.Dispose()
    }}
}}
Show-ScratchToast -Title '{safe_title}' -Body '{safe_body}'
"""
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    subprocess.run(
        ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", script],
        creationflags=flags,
        check=False,
        timeout=45,
    )