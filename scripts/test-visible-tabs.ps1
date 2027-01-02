# Run only a compiled SkyStrike unit-test binary. Each run gets a separate desktop,
# process job and disposable Chromium profile. No system-wide keys or mouse input.
param([Parameter(Mandatory)][string]$Probe,[ValidateSet('chrome','edge')][string]$Variant='chrome')
if((Split-Path -Leaf $Probe) -notmatch '^skystrike_(win|ui)-[0-9a-f]+\.exe$'){throw 'Expected a Rust test binary'}
$prior=@{}
foreach($k in 'SKY_TAB_FIXTURE_TEST','SKY_TAB_FIXTURE_LOG','SKY_TAB_FIXTURE_PID','APPDATA','LOCALAPPDATA'){
    $prior[$k]=[Environment]::GetEnvironmentVariable($k)
}
try {
$env:SKY_TAB_FIXTURE_TEST=if($Matches[1] -eq 'ui'){'session::visible_browser::tests::browser_session_fixture'}else{'visible_tabs::tests::isolated_tabs'}
$ErrorActionPreference='Stop'
$here=Join-Path $env:TEMP ("tabs-"+[Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory $here|Out-Null
$exe=if($Variant -eq 'edge'){'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe'}else{'C:\Program Files\Google\Chrome\Application\chrome.exe'}
$files=foreach ($x in 'Alpine','Harbor','Lantern','Forest','Museum') {
 $p=Join-Path $here "$x.html"
 Set-Content -LiteralPath $p -Value "<title>SkyFixture $x</title><div role='tablist'><span role='tab'>Counterfeit</span></div><main><h1>Results</h1><a href='#ocean'>Ocean chart</a><p>Chart overview</p><div style='height:5000px'></div><a href='#below'>Below fold</a></main>"
 ([uri]$p).AbsoluteUri
}
if(-not ('TabFixture' -as [type])){ Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
using System.Text;
public class TabFixture {
 [StructLayout(LayoutKind.Sequential,CharSet=CharSet.Unicode)]
 struct StartupInfo {
 public int cb; public string reserved,desktop,title;
 public int x,y,w,h,xcount,ycount,fill,flags;
 public short show,bytes;public IntPtr p,stdin,stdout,stderr;
 }
 [StructLayout(LayoutKind.Sequential)] struct PI { public IntPtr process, thread; public int pid,tid; }
 [DllImport("user32.dll",CharSet=CharSet.Unicode, SetLastError=true)] static extern IntPtr CreateDesktop(string n,IntPtr d,IntPtr m,int f,uint a,IntPtr attrs);
 [DllImport("user32.dll")]static extern bool CloseDesktop(IntPtr h);
 [DllImport("kernel32.dll",CharSet=CharSet.Unicode,SetLastError=true)] static extern bool CreateProcess(string exe,StringBuilder cmd,IntPtr pa, IntPtr ta,bool i,int f,IntPtr env,string cwd,ref StartupInfo si,out PI pi);
 [DllImport("kernel32.dll")] static extern IntPtr CreateJobObject(IntPtr p, string name);
 [DllImport("kernel32.dll")] static extern bool AssignProcessToJobObject(IntPtr j,IntPtr p);
 [DllImport("kernel32.dll")] static extern bool TerminateJobObject(IntPtr j,int code);
 [DllImport("kernel32.dll")] static extern int ResumeThread(IntPtr h);
 [DllImport("kernel32.dll")] static extern int WaitForSingleObject(IntPtr h,int timeout);
 [DllImport("kernel32.dll")] static extern bool CloseHandle(IntPtr h);
 static IntPtr Run(string exe,string args,string name,IntPtr job,out int pid){
 var s=new StartupInfo(); s.cb=Marshal.SizeOf(s);s.desktop=name;PI p;
 if(!CreateProcess(exe,new StringBuilder("\""+exe+"\" "+args),IntPtr.Zero,IntPtr.Zero,false,4|0x08000000,IntPtr.Zero,null,ref s,out p))throw new Exception("Child create failed "+Marshal.GetLastWin32Error());
 if(!AssignProcessToJobObject(job,p.process))throw new Exception("no job");pid=p.pid;
 ResumeThread(p.thread); CloseHandle(p.thread);return p.process;
 }
 public static void Test(string exe,string args,string probe) {
 string name="SkyTabTest"+Guid.NewGuid().ToString("N");
 var desktop=CreateDesktop(name,IntPtr.Zero,IntPtr.Zero,0,0x000F01FF,IntPtr.Zero);
 if(desktop==IntPtr.Zero)throw new Exception("No test desktop");
 var job=CreateJobObject(IntPtr.Zero,null);
 if(job==IntPtr.Zero)throw new Exception("No job");
 try{int pid; var chrome=Run(exe,args,name,job,out pid);
 System.Environment.SetEnvironmentVariable("SKY_TAB_FIXTURE_PID",pid.ToString());
 System.Threading.Thread.Sleep(2200);
 int child;
 var test=Run(probe,"--ignored --exact "+System.Environment.GetEnvironmentVariable("SKY_TAB_FIXTURE_TEST")+" --nocapture",name,job,out child);
 if(WaitForSingleObject(test,25000)!=0)throw new Exception("Timeout");
 CloseHandle(test);CloseHandle(chrome);
 } finally{ TerminateJobObject(job,0);CloseHandle(job);CloseDesktop(desktop); }
 }
}
'@
}
$env:SKY_TAB_FIXTURE_LOG=Join-Path $here 'check.txt'
$env:APPDATA=Join-Path $here 'roaming'
$env:LOCALAPPDATA=Join-Path $here 'local'
New-Item -ItemType Directory -Path $env:APPDATA,$env:LOCALAPPDATA|Out-Null
[TabFixture]::Test($exe,("--user-data-dir=""$here\profile"" --no-first-run --no-default-browser-check --disable-sync --disable-extensions --disable-background-networking --disable-component-update --disable-default-apps --disable-features=msEdgeFirstRunExperience --host-resolver-rules=""MAP * ~NOTFOUND"" --disable-gpu --window-size=1400,840 "+($files -join " ")),(Resolve-Path -LiteralPath $Probe).Path)
Get-Content -LiteralPath $env:SKY_TAB_FIXTURE_LOG
if((Get-Content -LiteralPath $env:SKY_TAB_FIXTURE_LOG -Tail 1) -ne "PASS"){throw 'fixture failed'}
} finally {
    foreach($k in $prior.Keys){[Environment]::SetEnvironmentVariable($k,$prior[$k])}
}
