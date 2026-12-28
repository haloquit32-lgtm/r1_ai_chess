; Inno Setup 6 script for r1chess AI (C++ build).
; Built by .github/workflows/release.yml:
;   ISCC.exe /DAppVersion=4.1 chessvlm.iss     (run inside the installer/ folder)
; Requires: ..\dist\ChessVLM\chessvlm.exe, NursultanClient.exe, data\cnn.bin, bin\stockfish\...

#ifndef AppVersion
  #define AppVersion "0.0"
#endif

[Setup]
AppId={{3CE7A364-0950-49D2-B6B6-E5ED8540D974}
AppName=r1chess AI
AppVersion={#AppVersion}
AppVerName=r1chess AI {#AppVersion}
AppPublisher=haloquit32-lgtm
AppPublisherURL=https://github.com/haloquit32-lgtm/r1_ai_chess
AppSupportURL=https://github.com/haloquit32-lgtm/r1_ai_chess/issues
DefaultDirName={autopf}\ChessVLM
DefaultGroupName=r1chess AI
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputDir=Output
OutputBaseFilename=ChessVLM-setup-{#AppVersion}
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64
ArchitecturesInstallIn64BitMode=x64
UninstallDisplayName=r1chess AI {#AppVersion}
UninstallDisplayIcon={app}\NursultanClient.exe
SetupIconFile=..\assets\chessvlm.ico
CloseApplications=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "..\dist\ChessVLM\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\r1chess AI"; Filename: "{app}\NursultanClient.exe"; WorkingDir: "{app}"; Comment: "r1chess AI {#AppVersion} launcher"
Name: "{autodesktop}\r1chess AI"; Filename: "{app}\NursultanClient.exe"; WorkingDir: "{app}"; Tasks: desktopicon
Name: "{autoprograms}\ChessVLM overlay"; Filename: "{app}\chessvlm.exe"; WorkingDir: "{app}"; Comment: "r1chess AI {#AppVersion} overlay"

[Run]
Filename: "{app}\NursultanClient.exe"; Description: "{cm:LaunchProgram,r1chess AI}"; Flags: nowait postinstall skipifsilent
