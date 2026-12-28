; Inno Setup 6 script for ChessVLM (Windows installer).
; Built by .github/workflows/release.yml:
;   ISCC.exe /DAppVersion=3.8 chessvlm.iss     (run inside the installer/ folder)
; Requires: ..\dist\ChessVLM\chessvlm-live.exe (PyInstaller one-dir build)

#ifndef AppVersion
  #define AppVersion "0.0"
#endif

[Setup]
AppId={{3CE7A364-0950-49D2-B6B6-E5ED8540D974}
AppName=ChessVLM
AppVersion={#AppVersion}
AppVerName=ChessVLM {#AppVersion}
AppPublisher=haloquit32-lgtm
AppPublisherURL=https://github.com/haloquit32-lgtm/r1_ai_chess
AppSupportURL=https://github.com/haloquit32-lgtm/r1_ai_chess/issues
DefaultDirName={autopf}\ChessVLM
DefaultGroupName=ChessVLM
DisableProgramGroupPage=yes
; per-user install (no administrator rights): the folder must stay writable,
; otherwise the built-in auto-updater cannot replace it when closing the app
PrivilegesRequired=lowest
OutputDir=Output
OutputBaseFilename=ChessVLM-setup-{#AppVersion}
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64
ArchitecturesInstallIn64BitMode=x64
UninstallDisplayName=ChessVLM {#AppVersion}
UninstallDisplayIcon={app}\chessvlm-live.exe
SetupIconFile=..\assets\chessvlm.ico
CloseApplications=yes

[Languages]
Name: "russian"; MessagesFile: "compiler:Languages\Russian.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "..\dist\ChessVLM\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\ChessVLM"; Filename: "{app}\chessvlm-live.exe"; WorkingDir: "{app}"; Comment: "ChessVLM {#AppVersion}"
Name: "{autodesktop}\ChessVLM"; Filename: "{app}\chessvlm-live.exe"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\chessvlm-live.exe"; Description: "{cm:LaunchProgram,ChessVLM}"; Flags: nowait postinstall skipifsilent
