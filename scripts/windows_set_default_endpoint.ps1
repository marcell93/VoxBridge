# Set Windows default audio endpoint by friendly-name substring and flow.
# Usage:
#   .\windows_set_default_endpoint.ps1 -Flow Capture -NameMatch "CABLE Output" -Roles All
#   .\windows_set_default_endpoint.ps1 -Flow Capture -DeviceId "{0.0.1.00000000}.{guid}" -Roles Communications
#   .\windows_set_default_endpoint.ps1 -Action GetDefaults
param(
    [ValidateSet("Capture", "Render")]
    [string]$Flow = "Capture",
    [string]$NameMatch = "",
    [string]$DeviceId = "",
    [ValidateSet("All", "Console", "Multimedia", "Communications")]
    [string]$Roles = "All",
    [ValidateSet("Set", "GetDefaults", "Resolve")]
    [string]$Action = "Set"
)

$ErrorActionPreference = "Stop"

Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;

public enum ERole : uint { eConsole = 0, eMultimedia = 1, eCommunications = 2 }
public enum EDataFlow : uint { eRender = 0, eCapture = 1 }

[Guid("5CDF2C82-841E-4546-9722-0CF740782BA3"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IAudioEndpointVolume {
    // stub — not used; keeps COM happy if queried
}

[Guid("D666063F-1587-4E43-81F1-B948E807363F"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IMMDevice {
    int Activate(ref Guid iid, int dwClsCtx, IntPtr pActivationParams, [MarshalAs(UnmanagedType.IUnknown)] out object ppInterface);
    int OpenPropertyStore(int stgmAccess, out IntPtr ppProperties);
    int GetId([MarshalAs(UnmanagedType.LPWStr)] out string ppstrId);
}

[Guid("A95664D2-9614-4F35-A746-DE8DB63617E6"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IMMDeviceEnumerator {
    int EnumAudioEndpoints(EDataFlow dataFlow, int dwStateMask, out IntPtr ppDevices);
    int GetDefaultAudioEndpoint(EDataFlow dataFlow, ERole role, out IMMDevice ppEndpoint);
    int GetDevice(string pwstrId, out IMMDevice ppDevice);
}

[ComImport, Guid("BCDE0395-E52F-467C-8E3D-C4579291692E")]
class MMDeviceEnumeratorComObject { }

[Guid("F8679F50-850A-41CF-9C72-430F290290C8"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IPolicyConfig {
    int GetMixFormat([MarshalAs(UnmanagedType.LPWStr)] string pszDeviceName, IntPtr ppFormat);
    int GetDeviceFormat([MarshalAs(UnmanagedType.LPWStr)] string pszDeviceName, int bDefault, IntPtr ppFormat);
    int ResetDeviceFormat([MarshalAs(UnmanagedType.LPWStr)] string pszDeviceName);
    int SetDeviceFormat([MarshalAs(UnmanagedType.LPWStr)] string pszDeviceName, IntPtr pEndpointFormat, IntPtr MixFormat);
    int GetProcessingPeriod([MarshalAs(UnmanagedType.LPWStr)] string pszDeviceName, int bDefault, IntPtr pmftDefaultPeriod, IntPtr pmftMinimumPeriod);
    int SetProcessingPeriod([MarshalAs(UnmanagedType.LPWStr)] string pszDeviceName, IntPtr pmftPeriod);
    int GetShareMode([MarshalAs(UnmanagedType.LPWStr)] string pszDeviceName, IntPtr pMode);
    int SetShareMode([MarshalAs(UnmanagedType.LPWStr)] string pszDeviceName, IntPtr mode);
    int GetPropertyValue([MarshalAs(UnmanagedType.LPWStr)] string pszDeviceName, IntPtr key, IntPtr pv);
    int SetPropertyValue([MarshalAs(UnmanagedType.LPWStr)] string pszDeviceName, IntPtr key, IntPtr pv);
    int SetDefaultEndpoint([MarshalAs(UnmanagedType.LPWStr)] string pszDeviceName, ERole role);
    int SetEndpointVisibility([MarshalAs(UnmanagedType.LPWStr)] string pszDeviceName, int bVisible);
}

[ComImport, Guid("870AF99C-171D-4F9E-AF0D-E63DF40C2BC9")]
class PolicyConfigClient { }

public static class VbAudioPolicy {
    public static string GetDefaultId(uint flow, uint role) {
        var enumerator = new MMDeviceEnumeratorComObject() as IMMDeviceEnumerator;
        IMMDevice device;
        Marshal.ThrowExceptionForHR(enumerator.GetDefaultAudioEndpoint((EDataFlow)flow, (ERole)role, out device));
        string id;
        Marshal.ThrowExceptionForHR(device.GetId(out id));
        return id;
    }

    public static void SetDefault(string deviceId, uint role) {
        var client = new PolicyConfigClient() as IPolicyConfig;
        Marshal.ThrowExceptionForHR(client.SetDefaultEndpoint(deviceId, (ERole)role));
    }
}
"@

function Get-EndpointIdByName {
    param([string]$FlowName, [string]$Match)
    $root = if ($FlowName -eq "Capture") {
        "HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\MMDevices\Audio\Capture"
    } else {
        "HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\MMDevices\Audio\Render"
    }
    $prefix = if ($FlowName -eq "Capture") { "{0.0.1.00000000}." } else { "{0.0.0.00000000}." }
    Get-ChildItem $root -ErrorAction Stop | ForEach-Object {
        $guid = $_.PSChildName
        $state = (Get-ItemProperty $_.PSPath -ErrorAction SilentlyContinue).DeviceState
        if ($state -ne 1) { return }
        $name = (Get-ItemProperty "$($_.PSPath)\Properties" -ErrorAction SilentlyContinue).'{a45c254e-df1c-4efd-8020-67d146a850e0},2'
        if ($null -ne $name -and $name -like "*$Match*") {
            [PSCustomObject]@{
                Name = $name
                DeviceId = "$prefix$guid"
            }
        }
    } | Select-Object -First 1
}

$flowNum = if ($Flow -eq "Capture") { 1 } else { 0 }

if ($Action -eq "GetDefaults") {
    $console = [VbAudioPolicy]::GetDefaultId($flowNum, 0)
    $multimedia = [VbAudioPolicy]::GetDefaultId($flowNum, 1)
    $communications = [VbAudioPolicy]::GetDefaultId($flowNum, 2)
    Write-Output ("CONSOLE=" + $console)
    Write-Output ("MULTIMEDIA=" + $multimedia)
    Write-Output ("COMMUNICATIONS=" + $communications)
    exit 0
}

if (-not $DeviceId) {
    if (-not $NameMatch) { throw "NameMatch or DeviceId required" }
    $resolved = Get-EndpointIdByName -FlowName $Flow -Match $NameMatch
    if (-not $resolved) { throw "No $Flow device matching '$NameMatch'" }
    $DeviceId = $resolved.DeviceId
    Write-Output ("RESOLVED_NAME=" + $resolved.Name)
    Write-Output ("RESOLVED_ID=" + $DeviceId)
    if ($Action -eq "Resolve") { exit 0 }
}

$roleList = switch ($Roles) {
    "Console" { @(0) }
    "Multimedia" { @(1) }
    "Communications" { @(2) }
    default { @(0, 1, 2) }
}

foreach ($role in $roleList) {
    [VbAudioPolicy]::SetDefault($DeviceId, $role)
    Write-Output ("SET_ROLE_$role=$DeviceId")
}
