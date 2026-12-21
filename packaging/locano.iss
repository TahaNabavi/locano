; Inno Setup script for the Locano AI Studio Windows x64 installer.
;
; The version, staging directory, output directory, output name and icon path are
; supplied by scripts/build/build_windows.py through ISCC /D defines. The defaults
; below allow a manual test compile from the repository root.

#ifndef LocanoVersion
  #define LocanoVersion "1.0.0"
#endif
#ifndef LocanoVersion4
  #define LocanoVersion4 "1.0.0.0"
#endif
#ifndef LocanoSourceDir
  #define LocanoSourceDir "..\dist\LocanoAIStudio"
#endif
#ifndef LocanoOutputDir
  #define LocanoOutputDir "..\release"
#endif
#ifndef LocanoOutputBaseFilename
  #define LocanoOutputBaseFilename "Locano-" + LocanoVersion + "-Windows-x64-Installer"
#endif
#ifndef LocanoIconFile
  #define LocanoIconFile "..\assets\icon.ico"
#endif
#ifndef LocanoLicenseFile
  #define LocanoLicenseFile "..\LICENSE"
#endif

#define LocanoAppName "Locano AI Studio"
#define LocanoAppExeName "LocanoAIStudio.exe"
#define LocanoPublisher "LocalAIStudio"
#define LocanoRepoURL "https://github.com/TahaNabavi/locano"

[Setup]
AppId={{D1132C94-E937-4E30-8294-66494B71B7BF}
AppName={#LocanoAppName}
AppVersion={#LocanoVersion}
AppVerName={#LocanoAppName} {#LocanoVersion}
AppPublisher={#LocanoPublisher}
AppPublisherURL={#LocanoRepoURL}
AppSupportURL={#LocanoRepoURL}/issues
AppUpdatesURL={#LocanoRepoURL}/releases
AppCopyright=Copyright (c) 2026 {#LocanoPublisher}
AppComments=Locano - Your Local AI Manager
DefaultDirName={autopf}\{#LocanoAppName}
DefaultGroupName={#LocanoAppName}
DisableProgramGroupPage=yes
DisableWelcomePage=no
LicenseFile={#LocanoLicenseFile}
OutputDir={#LocanoOutputDir}
OutputBaseFilename={#LocanoOutputBaseFilename}
SetupIconFile={#LocanoIconFile}
UninstallDisplayIcon={app}\{#LocanoAppExeName}
UninstallDisplayName={#LocanoAppName}
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64os
ArchitecturesInstallIn64BitMode=x64os
MinVersion=10.0
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
AllowNoIcons=yes
CloseApplications=yes
RestartApplications=no
SetupLogging=yes
VersionInfoVersion={#LocanoVersion4}
VersionInfoProductVersion={#LocanoVersion4}
VersionInfoProductName={#LocanoAppName}
VersionInfoDescription={#LocanoAppName} Setup
VersionInfoCompany={#LocanoPublisher}
VersionInfoCopyright=Copyright (c) 2026 {#LocanoPublisher}

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: checkedonce

[Files]
; The staged package already contains the PyInstaller onedir bundle, README.txt and
; LICENSE. Excludes are a defensive second line so models, user data and logs can
; never be installed even if they somehow appear in the staging directory.
Source: "{#LocanoSourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs; Excludes: "portable.flag,*.log,*.db,*.sqlite,*.sqlite3,*.gguf,*.ggml,*.safetensors,secrets.dat,settings.json"

[Icons]
Name: "{autoprograms}\{#LocanoAppName}"; Filename: "{app}\{#LocanoAppExeName}"; WorkingDir: "{app}"
Name: "{autoprograms}\Uninstall {#LocanoAppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#LocanoAppName}"; Filename: "{app}\{#LocanoAppExeName}"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#LocanoAppExeName}"; Description: "{cm:LaunchProgram,{#LocanoAppName}}"; Flags: nowait postinstall skipifsilent

; No [UninstallDelete] entries: uninstalling removes application files only and
; leaves user data in %APPDATA%\LocalAIStudio (or the portable data folder) intact.
