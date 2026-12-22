<#
.SYNOPSIS
    Machine-readable runtime diagnostics for a running locano_probe-instrumented
    llama-server process.

.DESCRIPTION
    Inspects the target process (path, loaded modules, hashes, build metadata),
    connects to the locano_probe named pipe with real Win32 calls, performs the
    Hello/HelloAck handshake, requests LocanoProbeDiagnostics over the wire,
    optionally enables capture, samples real TensorEvent messages, and reports
    the probe log path. Output is JSON on stdout (and optionally written to
    -OutputJson). Progress/errors go to the information stream, never stdout.

    The script is read-only with respect to the target process. It only sends
    HelloAck, Diagnostics, (optionally) CaptureConfig and a final Shutdown that
    closes this diagnostic pipe connection only - it does not stop the process.

.PARAMETER ProcessId
    Target process id. When 0, the script locates the process by -ProcessName.

.PARAMETER ProcessName
    Process name to look up when -ProcessId is 0 (default: llama-server).

.PARAMETER RuntimeDir
    llama.cpp runtime directory used to inspect on-disk files and logs.

.PARAMETER PipeName
    Named pipe name (default: \\.\pipe\locano_probe).

.PARAMETER TimeoutMs
    Per-operation Win32 pipe timeout in milliseconds (default: 3000).

.PARAMETER SampleSeconds
    How long to listen for asynchronous TensorEvent messages (default: 3).

.PARAMETER MaxEvents
    Maximum TensorEvent messages to read during the sample window (default: 3).

.PARAMETER EnableCapture
    Send a capture-enabled LocanoCaptureConfig (max_tensors_per_second=0,
    max_tensor_bytes=-CaptureMaxBytes, max_pending_events=1000, CPU+CUDA).
    Without this switch the running capture configuration is left untouched.

.PARAMETER CaptureMaxBytes
    max_tensor_bytes used with -EnableCapture (0..4096, default 4096).

.PARAMETER OutputJson
    Optional path to also write the JSON report to.

.PARAMETER Pretty
    Emit indented JSON (default: compact JSON). Either form is valid JSON.

.EXAMPLE
    pwsh -File diagnose_locano_probe.ps1 -ProcessName llama-server -SampleSeconds 5

.EXAMPLE
    powershell -File diagnose_locano_probe.ps1 -ProcessId 1234 -EnableCapture -OutputJson report.json
#>

[CmdletBinding()]
param(
    [int]$ProcessId = 0,
    [string]$ProcessName = "llama-server",
    [string]$RuntimeDir = "C:\AI\llama.cpp",
    [string]$PipeName = "\\.\pipe\locano_probe",
    [int]$TimeoutMs = 3000,
    [int]$SampleSeconds = 3,
    [int]$MaxEvents = 3,
    [switch]$EnableCapture,
    [int]$CaptureMaxBytes = 4096,
    [string]$OutputJson = "",
    [switch]$Pretty
)

$ErrorActionPreference = "Stop"

$csharpSource = @'
using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.Diagnostics;
using System.IO;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;

public class LocanoHelloInfo
{
    public int ProtocolVersion;
    public int MinClientVersion;
    public uint Pid;
    public uint Capabilities;
    public int MaxPayloadSize;
    public int MaxCaptureBytes;
    public string ProbeVersion = "";
    public string SourceCommit = "";
}

public class LocanoEventInfo
{
    public int Version;
    public long TimestampUs;
    public long TensorId;
    public int Op;
    public int Type;
    public int Ndim;
    public long Nelements;
    public string Name = "";
    public string Backend = "";
    public int LayerIndex;
    public int CaptureSize;
    public string CaptureSha256 = "";
}

public class LocanoDiagInfo
{
    public int StructSize;
    public int ProtocolVersion;
    public int State;
    public string StateName = "";
    public uint Flags;
    public string[] ActiveFlags = new string[0];
    public int LastErrorComponent;
    public int LastErrorOperationId;
    public uint Pid;
    public uint UptimeMs;
    public ulong LastWin32Error;
    public ulong InitAttempts;
    public ulong InitFailures;
    public ulong OriginalDllLoadFailures;
    public ulong ExportsResolved;
    public ulong ExportsMissing;
    public ulong RequiredExportsTotal;
    public ulong OptionalExportsTotal;
    public ulong IpcConnectionAttempts;
    public ulong IpcConnectionsAccepted;
    public ulong IpcDisconnects;
    public ulong IpcHandshakeFailures;
    public ulong IpcHandshakesCompleted;
    public ulong IpcServerErrors;
    public ulong IpcStartFailures;
    public ulong IpcMessagesSent;
    public ulong IpcMessagesReceived;
    public ulong IpcReadFailures;
    public ulong IpcWriteFailures;
    public ulong IpcInvalidMessages;
    public ulong IpcBytesSent;
    public ulong IpcBytesReceived;
    public ulong InterceptionExportCalls;
    public ulong InterceptionTensorGetCalls;
    public ulong InterceptionCallbackAskCalls;
    public ulong InterceptionCallbackExecCalls;
    public ulong TensorEventsGenerated;
    public ulong TensorEventsSent;
    public ulong TensorEventsDropped;
    public ulong TensorCaptureFailures;
    public ulong PendingEvents;
    public string LogPath = "";
    public string ProxyPath = "";
    public string ProxySha256 = "";
    public string OriginalPath = "";
    public string OriginalSha256 = "";
    public string OriginalVersion = "";
    public string BuildVersion = "";
    public string BuildCommit = "";
    public string LastErrorOperation = "";
    public string LastErrorMessage = "";
}

public class LocanoPipeReport
{
    public bool Connected;
    public bool HandshakeCompleted;
    public bool HandshakeVerified;
    public bool PidMatches;
    public int Win32Error;
    public string Error = "";
    public long ConnectElapsedMs;
    public LocanoHelloInfo Hello;
    public LocanoDiagInfo DiagnosticsBefore;
    public LocanoDiagInfo DiagnosticsAfter;
    public bool CaptureConfigRequested;
    public bool CaptureConfigApplied;
    public bool CaptureEnabled;
    public string CaptureStatus = "";
    public string CaptureError = "";
    public bool ShutdownSent;
    public bool SampleTimedOut;
    public string SamplingNote = "";
    public int SampleReadError;
    public long SamplingElapsedMs;
    public int[] MessageTypesSeen = new int[0];
    public LocanoEventInfo[] Events = new LocanoEventInfo[0];
    public int EventsObserved;
    public bool InterceptionObserved;
    public bool TensorEventsReceivedByClient;
}

public static class LocanoProbePipe
{
    private const uint GENERIC_READ = 0x80000000;
    private const uint GENERIC_WRITE = 0x40000000;
    private const uint OPEN_EXISTING = 3;
    private const uint FILE_FLAG_OVERLAPPED = 0x40000000;
    private const int ERROR_IO_PENDING = 997;
    private const int ERROR_PIPE_BUSY = 231;
    private const int ERROR_TIMEOUT = 1460;
    private const int ERROR_SEM_TIMEOUT = 121;
    private const int ERROR_BROKEN_PIPE = 109;
    private const int ERROR_FILE_NOT_FOUND = 2;
    private const int ERROR_ACCESS_DENIED = 5;
    private const int ERROR_INVALID_DATA = 13;
    private const int WAIT_OBJECT_0 = 0;
    private const int WAIT_TIMEOUT = 258;
    private const int MAGIC = 0x4C4F434E;
    private const int PROTOCOL_VERSION = 1;
    private const int DIAG_SIZE = 3962;
    private const int EVENT_SIZE = 4400;
    private const int MAX_PAYLOAD = 65536;

    [StructLayout(LayoutKind.Sequential)]
    private struct NativeOverlapped
    {
        public UIntPtr Internal;
        public UIntPtr InternalHigh;
        public uint Offset;
        public uint OffsetHigh;
        public IntPtr hEvent;
    }

    [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
    private static extern IntPtr CreateFileW(string lpFileName, uint dwDesiredAccess, uint dwShareMode, IntPtr lpSecurityAttributes, uint dwCreationDisposition, uint dwFlagsAndAttributes, IntPtr hTemplateFile);
    [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
    private static extern bool WaitNamedPipeW(string lpNamedPipeName, uint nTimeOut);
    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool WriteFile(IntPtr hFile, IntPtr lpBuffer, uint nNumberOfBytesToWrite, IntPtr lpNumberOfBytesWritten, IntPtr lpOverlapped);
    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool ReadFile(IntPtr hFile, IntPtr lpBuffer, uint nNumberOfBytesToRead, IntPtr lpNumberOfBytesRead, IntPtr lpOverlapped);
    [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
    private static extern IntPtr CreateEventW(IntPtr lpEventAttributes, bool bManualReset, bool bInitialState, string lpName);
    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool ResetEvent(IntPtr hEvent);
    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern uint WaitForSingleObject(IntPtr hHandle, uint dwMilliseconds);
    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool CancelIoEx(IntPtr hFile, IntPtr lpOverlapped);
    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool GetOverlappedResult(IntPtr hFile, IntPtr lpOverlapped, out uint lpNumberOfBytesTransferred, bool bWait);
    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool CloseHandle(IntPtr hObject);

    private sealed class PipeSession : IDisposable
    {
        public IntPtr Handle = new IntPtr(-1);
        public IntPtr EventHandle = IntPtr.Zero;
        public int LastWin32Error = 0;
        public string LastError = "";
        private readonly int ovSize = Marshal.SizeOf(typeof(NativeOverlapped));

        public void Fail(int code, string message)
        {
            LastWin32Error = code;
            LastError = message;
        }

        public static string DescribeError(int code)
        {
            if (code == 0) return "success";
            try { return new Win32Exception(code).Message; }
            catch (Exception) { return "Win32 error " + code; }
        }

        public bool Open(string pipeName, int timeoutMs)
        {
            Stopwatch sw = Stopwatch.StartNew();
            while (true)
            {
                IntPtr h = CreateFileW(pipeName, GENERIC_READ | GENERIC_WRITE, 0, IntPtr.Zero, OPEN_EXISTING, FILE_FLAG_OVERLAPPED, IntPtr.Zero);
                if (h != new IntPtr(-1) && h != IntPtr.Zero)
                {
                    Handle = h;
                    EventHandle = CreateEventW(IntPtr.Zero, true, false, null);
                    if (EventHandle == IntPtr.Zero)
                    {
                        Fail(Marshal.GetLastWin32Error(), "CreateEventW failed: " + Marshal.GetLastWin32Error());
                        CloseHandle(Handle);
                        Handle = new IntPtr(-1);
                        return false;
                    }
                    return true;
                }
                int err = Marshal.GetLastWin32Error();
                if (err == ERROR_PIPE_BUSY)
                {
                    long remaining = (long)timeoutMs - sw.ElapsedMilliseconds;
                    if (remaining <= 0)
                    {
                        Fail(ERROR_TIMEOUT, "timed out waiting for busy pipe " + pipeName);
                        return false;
                    }
                    uint slice = (uint)Math.Min(remaining, 500);
                    if (!WaitNamedPipeW(pipeName, slice))
                    {
                        int werr = Marshal.GetLastWin32Error();
                        if (werr == ERROR_SEM_TIMEOUT)
                        {
                            if ((long)timeoutMs - sw.ElapsedMilliseconds <= 0)
                            {
                                Fail(ERROR_TIMEOUT, "timed out waiting for busy pipe " + pipeName);
                                return false;
                            }
                            continue;
                        }
                        Fail(werr, "WaitNamedPipeW failed (" + werr + ": " + DescribeError(werr) + ")");
                        return false;
                    }
                    continue;
                }
                if (err == ERROR_FILE_NOT_FOUND)
                    Fail(err, "probe pipe not found (" + pipeName + "); is locano_probe initialized in the target process?");
                else if (err == ERROR_ACCESS_DENIED)
                    Fail(err, "access denied opening probe pipe " + pipeName);
                else
                    Fail(err, "CreateFileW failed (" + err + ": " + DescribeError(err) + ")");
                return false;
            }
        }

        public bool WriteAll(byte[] data, int timeoutMs)
        {
            int offset = 0;
            while (offset < data.Length)
            {
                int chunk = data.Length - offset;
                IntPtr buf = Marshal.AllocHGlobal(chunk);
                IntPtr ovPtr = Marshal.AllocHGlobal(ovSize);
                try
                {
                    Marshal.Copy(data, offset, buf, chunk);
                    NativeOverlapped ov = new NativeOverlapped();
                    ov.hEvent = EventHandle;
                    Marshal.StructureToPtr(ov, ovPtr, false);
                    ResetEvent(EventHandle);
                    uint written = 0;
                    bool ok = WriteFile(Handle, buf, (uint)chunk, IntPtr.Zero, ovPtr);
                    if (!ok)
                    {
                        int err = Marshal.GetLastWin32Error();
                        if (err != ERROR_IO_PENDING)
                        {
                            Fail(err, "WriteFile failed (" + err + ": " + DescribeError(err) + ")");
                            return false;
                        }
                        uint w = WaitForSingleObject(EventHandle, (uint)Math.Max(0, timeoutMs));
                        if (w != WAIT_OBJECT_0)
                        {
                            CancelIoEx(Handle, ovPtr);
                            GetOverlappedResult(Handle, ovPtr, out written, true);
                            if (w == WAIT_TIMEOUT) Fail(ERROR_TIMEOUT, "timed out writing to pipe");
                            else Fail(Marshal.GetLastWin32Error(), "WaitForSingleObject(write) failed");
                            return false;
                        }
                    }
                    if (!GetOverlappedResult(Handle, ovPtr, out written, false))
                    {
                        int err = Marshal.GetLastWin32Error();
                        Fail(err, "WriteFile completion failed (" + err + ": " + DescribeError(err) + ")");
                        return false;
                    }
                    if (written == 0 || written > (uint)chunk)
                    {
                        Fail(ERROR_BROKEN_PIPE, "WriteFile wrote " + written + " of " + chunk + " bytes");
                        return false;
                    }
                    offset += (int)written;
                }
                finally
                {
                    Marshal.FreeHGlobal(buf);
                    Marshal.FreeHGlobal(ovPtr);
                }
            }
            return true;
        }

        public bool ReadExact(byte[] dst, int offset, int count, int timeoutMs)
        {
            Stopwatch sw = Stopwatch.StartNew();
            int done = 0;
            while (done < count)
            {
                long remaining = (long)timeoutMs - sw.ElapsedMilliseconds;
                if (remaining <= 0)
                {
                    Fail(ERROR_TIMEOUT, "timed out reading from pipe after " + done + " of " + count + " bytes");
                    return false;
                }
                int chunk = count - done;
                IntPtr buf = Marshal.AllocHGlobal(chunk);
                IntPtr ovPtr = Marshal.AllocHGlobal(ovSize);
                try
                {
                    NativeOverlapped ov = new NativeOverlapped();
                    ov.hEvent = EventHandle;
                    Marshal.StructureToPtr(ov, ovPtr, false);
                    ResetEvent(EventHandle);
                    uint got = 0;
                    bool ok = ReadFile(Handle, buf, (uint)chunk, IntPtr.Zero, ovPtr);
                    if (!ok)
                    {
                        int err = Marshal.GetLastWin32Error();
                        if (err != ERROR_IO_PENDING)
                        {
                            Fail(err, "ReadFile failed (" + err + ": " + DescribeError(err) + ")");
                            return false;
                        }
                        uint w = WaitForSingleObject(EventHandle, (uint)Math.Max(0, remaining));
                        if (w != WAIT_OBJECT_0)
                        {
                            CancelIoEx(Handle, ovPtr);
                            GetOverlappedResult(Handle, ovPtr, out got, true);
                            if (w == WAIT_TIMEOUT) Fail(ERROR_TIMEOUT, "timed out reading from pipe after " + done + " of " + count + " bytes");
                            else Fail(Marshal.GetLastWin32Error(), "WaitForSingleObject(read) failed");
                            return false;
                        }
                    }
                    if (!GetOverlappedResult(Handle, ovPtr, out got, false))
                    {
                        int err = Marshal.GetLastWin32Error();
                        Fail(err, "ReadFile completion failed (" + err + ": " + DescribeError(err) + ")");
                        return false;
                    }
                    if (got == 0)
                    {
                        Fail(ERROR_BROKEN_PIPE, "pipe closed by server after " + (offset + done) + " of " + (offset + count) + " bytes");
                        return false;
                    }
                    if (got > (uint)chunk)
                    {
                        Fail(ERROR_INVALID_DATA, "ReadFile returned more bytes than requested");
                        return false;
                    }
                    Marshal.Copy(buf, dst, offset + done, (int)got);
                    done += (int)got;
                }
                finally
                {
                    Marshal.FreeHGlobal(buf);
                    Marshal.FreeHGlobal(ovPtr);
                }
            }
            return true;
        }

        public bool SendFrame(int msgType, byte[] payload, int timeoutMs)
        {
            if (payload == null) payload = new byte[0];
            byte[] frame = new byte[16 + payload.Length];
            WriteInt32(frame, 0, MAGIC);
            WriteInt32(frame, 4, PROTOCOL_VERSION);
            WriteInt32(frame, 8, msgType);
            WriteInt32(frame, 12, payload.Length);
            if (payload.Length > 0) Array.Copy(payload, 0, frame, 16, payload.Length);
            return WriteAll(frame, timeoutMs);
        }

        public bool RecvFrame(int timeoutMs, out int msgType, out byte[] payload)
        {
            msgType = -1;
            payload = null;
            byte[] hdr = new byte[16];
            if (!ReadExact(hdr, 0, 16, timeoutMs)) return false;
            int magic = BitConverter.ToInt32(hdr, 0);
            int version = BitConverter.ToInt32(hdr, 4);
            int type = BitConverter.ToInt32(hdr, 8);
            int size = BitConverter.ToInt32(hdr, 12);
            if (magic != MAGIC)
            {
                Fail(ERROR_INVALID_DATA, "invalid IPC header magic 0x" + magic.ToString("X8"));
                return false;
            }
            if (version != PROTOCOL_VERSION)
            {
                Fail(ERROR_INVALID_DATA, "unsupported protocol version " + version);
                return false;
            }
            if (size < 0 || size > MAX_PAYLOAD)
            {
                Fail(ERROR_INVALID_DATA, "invalid payload size " + size);
                return false;
            }
            byte[] body = new byte[size];
            if (size > 0 && !ReadExact(body, 0, size, timeoutMs)) return false;
            msgType = type;
            payload = body;
            return true;
        }

        public void Dispose()
        {
            if (Handle != new IntPtr(-1) && Handle != IntPtr.Zero)
            {
                CancelIoEx(Handle, IntPtr.Zero);
                CloseHandle(Handle);
                Handle = new IntPtr(-1);
            }
            if (EventHandle != IntPtr.Zero)
            {
                CloseHandle(EventHandle);
                EventHandle = IntPtr.Zero;
            }
        }
    }

    private static void WriteInt32(byte[] buffer, int offset, int value)
    {
        Array.Copy(BitConverter.GetBytes(value), 0, buffer, offset, 4);
    }

    private static string ReadCString(byte[] data, int offset, int size)
    {
        int end = offset;
        int limit = offset + size;
        while (end < limit && data[end] != 0) end++;
        if (end >= limit) return Encoding.UTF8.GetString(data, offset, size);
        return Encoding.UTF8.GetString(data, offset, end - offset);
    }

    private static string Sha256Hex(byte[] data, int length)
    {
        using (SHA256 sha = SHA256.Create())
        {
            byte[] hash = sha.ComputeHash(data, 0, length);
            StringBuilder sb = new StringBuilder(hash.Length * 2);
            for (int i = 0; i < hash.Length; i++) sb.Append(hash[i].ToString("x2"));
            return sb.ToString();
        }
    }

    private static LocanoHelloInfo ParseHello(byte[] p)
    {
        LocanoHelloInfo h = new LocanoHelloInfo();
        h.ProtocolVersion = BitConverter.ToInt32(p, 0);
        h.MinClientVersion = BitConverter.ToInt32(p, 4);
        h.Pid = BitConverter.ToUInt32(p, 8);
        h.Capabilities = BitConverter.ToUInt32(p, 12);
        h.MaxPayloadSize = BitConverter.ToInt32(p, 16);
        h.MaxCaptureBytes = BitConverter.ToInt32(p, 20);
        h.ProbeVersion = ReadCString(p, 24, 32);
        h.SourceCommit = ReadCString(p, 56, 64);
        return h;
    }

    private static string StateName(int state)
    {
        switch (state)
        {
            case 0: return "UNINITIALIZED";
            case 1: return "INITIALIZING";
            case 2: return "READY";
            case 3: return "STOPPING";
            case 4: return "STOPPED";
            case 5: return "FAILED";
            default: return "UNKNOWN(" + state + ")";
        }
    }

    private static string[] ActiveFlags(uint flags)
    {
        string[] names = new string[] {
            "DLL_LOADED", "ORIGINAL_DLL_LOADED", "EXPORTS_RESOLVED", "PROBE_INITIALIZED",
            "IPC_SERVER_RUNNING", "IPC_CLIENT_CONNECTED", "HANDSHAKE_COMPLETED",
            "INTERCEPTION_OBSERVED", "TENSOR_CAPTURE_ENABLED", "TENSOR_EVENTS_RECEIVED",
            "INIT_FAILED"
        };
        List<string> active = new List<string>();
        for (int i = 0; i < names.Length; i++)
        {
            if ((flags & (1u << i)) != 0) active.Add(names[i]);
        }
        return active.ToArray();
    }

    private static bool TryParseDiagnostics(byte[] p, out LocanoDiagInfo d, out string error)
    {
        d = null;
        error = "";
        if (p == null || p.Length != DIAG_SIZE)
        {
            error = "Diagnostics payload is " + (p == null ? 0 : p.Length) + " bytes, expected " + DIAG_SIZE;
            return false;
        }
        try
        {
            using (MemoryStream ms = new MemoryStream(p))
            using (BinaryReader br = new BinaryReader(ms))
            {
                LocanoDiagInfo info = new LocanoDiagInfo();
                info.StructSize = br.ReadInt32();
                info.ProtocolVersion = br.ReadInt32();
                info.State = br.ReadInt32();
                info.Flags = br.ReadUInt32();
                info.LastErrorComponent = br.ReadInt32();
                info.LastErrorOperationId = br.ReadInt32();
                info.Pid = br.ReadUInt32();
                info.UptimeMs = br.ReadUInt32();
                info.LastWin32Error = br.ReadUInt64();
                if (info.StructSize != DIAG_SIZE)
                {
                    error = "Diagnostics struct_size " + info.StructSize + " != " + DIAG_SIZE;
                    return false;
                }
                if (info.ProtocolVersion != PROTOCOL_VERSION)
                {
                    error = "Diagnostics protocol version " + info.ProtocolVersion + " != " + PROTOCOL_VERSION;
                    return false;
                }
                info.InitAttempts = br.ReadUInt64();
                info.InitFailures = br.ReadUInt64();
                info.OriginalDllLoadFailures = br.ReadUInt64();
                info.ExportsResolved = br.ReadUInt64();
                info.ExportsMissing = br.ReadUInt64();
                info.RequiredExportsTotal = br.ReadUInt64();
                info.OptionalExportsTotal = br.ReadUInt64();
                info.IpcConnectionAttempts = br.ReadUInt64();
                info.IpcConnectionsAccepted = br.ReadUInt64();
                info.IpcDisconnects = br.ReadUInt64();
                info.IpcHandshakeFailures = br.ReadUInt64();
                info.IpcHandshakesCompleted = br.ReadUInt64();
                info.IpcServerErrors = br.ReadUInt64();
                info.IpcStartFailures = br.ReadUInt64();
                info.IpcMessagesSent = br.ReadUInt64();
                info.IpcMessagesReceived = br.ReadUInt64();
                info.IpcReadFailures = br.ReadUInt64();
                info.IpcWriteFailures = br.ReadUInt64();
                info.IpcInvalidMessages = br.ReadUInt64();
                info.IpcBytesSent = br.ReadUInt64();
                info.IpcBytesReceived = br.ReadUInt64();
                info.InterceptionExportCalls = br.ReadUInt64();
                info.InterceptionTensorGetCalls = br.ReadUInt64();
                info.InterceptionCallbackAskCalls = br.ReadUInt64();
                info.InterceptionCallbackExecCalls = br.ReadUInt64();
                info.TensorEventsGenerated = br.ReadUInt64();
                info.TensorEventsSent = br.ReadUInt64();
                info.TensorEventsDropped = br.ReadUInt64();
                info.TensorCaptureFailures = br.ReadUInt64();
                info.PendingEvents = br.ReadUInt64();
                info.LogPath = ReadCString(p, (int)ms.Position, 1024); ms.Position += 1024;
                info.ProxyPath = ReadCString(p, (int)ms.Position, 1024); ms.Position += 1024;
                info.ProxySha256 = ReadCString(p, (int)ms.Position, 65); ms.Position += 65;
                info.OriginalPath = ReadCString(p, (int)ms.Position, 1024); ms.Position += 1024;
                info.OriginalSha256 = ReadCString(p, (int)ms.Position, 65); ms.Position += 65;
                info.OriginalVersion = ReadCString(p, (int)ms.Position, 64); ms.Position += 64;
                info.BuildVersion = ReadCString(p, (int)ms.Position, 32); ms.Position += 32;
                info.BuildCommit = ReadCString(p, (int)ms.Position, 64); ms.Position += 64;
                info.LastErrorOperation = ReadCString(p, (int)ms.Position, 64); ms.Position += 64;
                info.LastErrorMessage = ReadCString(p, (int)ms.Position, 256); ms.Position += 256;
                info.StateName = StateName(info.State);
                info.ActiveFlags = ActiveFlags(info.Flags);
                d = info;
                return true;
            }
        }
        catch (Exception ex)
        {
            error = "Diagnostics parse exception: " + ex.Message;
            return false;
        }
    }

    private static bool TryParseEvent(byte[] p, out LocanoEventInfo ev, out string error)
    {
        ev = null;
        error = "";
        if (p == null || p.Length != EVENT_SIZE)
        {
            error = "TensorEvent payload is " + (p == null ? 0 : p.Length) + " bytes, expected " + EVENT_SIZE;
            return false;
        }
        try
        {
            using (MemoryStream ms = new MemoryStream(p))
            using (BinaryReader br = new BinaryReader(ms))
            {
                LocanoEventInfo info = new LocanoEventInfo();
                info.Version = br.ReadInt32();
                info.TimestampUs = br.ReadInt64();
                info.TensorId = br.ReadInt64();
                info.Op = br.ReadInt32();
                info.Type = br.ReadInt32();
                info.Ndim = br.ReadInt32();
                info.Nelements = br.ReadInt64();
                for (int i = 0; i < 8; i++) br.ReadInt64();
                info.Name = ReadCString(p, (int)ms.Position, 128); ms.Position += 128;
                info.Backend = ReadCString(p, (int)ms.Position, 64); ms.Position += 64;
                info.LayerIndex = br.ReadInt32();
                info.CaptureSize = br.ReadInt32();
                if (info.Version != PROTOCOL_VERSION)
                {
                    error = "TensorEvent version " + info.Version + " != " + PROTOCOL_VERSION;
                    return false;
                }
                if (info.CaptureSize < 0 || info.CaptureSize > 4096)
                {
                    error = "TensorEvent capture_size " + info.CaptureSize + " out of range";
                    return false;
                }
                byte[] capture = br.ReadBytes(4096);
                info.CaptureSha256 = info.CaptureSize > 0 ? Sha256Hex(capture, info.CaptureSize) : "";
                ev = info;
                return true;
            }
        }
        catch (Exception ex)
        {
            error = "TensorEvent parse exception: " + ex.Message;
            return false;
        }
    }

    private static bool ReadUntil(PipeSession s, List<int> typesSeen, List<LocanoEventInfo> events, int wantedType, int timeoutMs, out byte[] payload)
    {
        payload = null;
        Stopwatch sw = Stopwatch.StartNew();
        while (true)
        {
            long remaining = (long)timeoutMs - sw.ElapsedMilliseconds;
            if (remaining <= 0)
            {
                s.Fail(ERROR_TIMEOUT, "timed out waiting for message type " + wantedType);
                return false;
            }
            int type;
            byte[] body;
            if (!s.RecvFrame((int)remaining, out type, out body)) return false;
            typesSeen.Add(type);
            if (type == wantedType)
            {
                payload = body;
                return true;
            }
            if (type == 2 && body.Length == EVENT_SIZE)
            {
                LocanoEventInfo ev;
                string perr;
                if (TryParseEvent(body, out ev, out perr)) events.Add(ev);
            }
        }
    }

    private static byte[] BuildCaptureConfig(int maxBytes)
    {
        if (maxBytes < 0) maxBytes = 0;
        if (maxBytes > 4096) maxBytes = 4096;
        byte[] cfg = new byte[536];
        WriteInt32(cfg, 0, 1);              // enabled
        WriteInt32(cfg, 4, 0);              // max_tensors_per_second (0 = unlimited)
        WriteInt32(cfg, 8, maxBytes);       // max_tensor_bytes
        WriteInt32(cfg, 12, 1000);          // max_pending_events
        // name_filter [16..272) and op_filter [272..528) stay empty (NUL padded)
        WriteInt32(cfg, 528, 1);            // capture_cpu
        WriteInt32(cfg, 532, 1);            // capture_cuda
        return cfg;
    }

    public static LocanoPipeReport Run(string pipeName, uint targetPid, int timeoutMs, int sampleSeconds, int maxEvents, bool enableCapture, int captureMaxBytes)
    {
        LocanoPipeReport rep = new LocanoPipeReport();
        List<int> typesSeen = new List<int>();
        List<LocanoEventInfo> events = new List<LocanoEventInfo>();
        Stopwatch connectSw = Stopwatch.StartNew();
        Stopwatch sampleSw = new Stopwatch();

        using (PipeSession s = new PipeSession())
        {
            try
            {
                if (!s.Open(pipeName, timeoutMs))
                {
                    rep.Win32Error = s.LastWin32Error;
                    rep.Error = s.LastError;
                    rep.ConnectElapsedMs = connectSw.ElapsedMilliseconds;
                    return rep;
                }
                rep.Connected = true;
                rep.ConnectElapsedMs = connectSw.ElapsedMilliseconds;

                int type;
                byte[] payload;
                if (!s.RecvFrame(timeoutMs, out type, out payload))
                {
                    rep.Win32Error = s.LastWin32Error;
                    rep.Error = "waiting for Hello: " + s.LastError;
                    return rep;
                }
                typesSeen.Add(type);
                if (type != 0)
                {
                    rep.Win32Error = ERROR_INVALID_DATA;
                    rep.Error = "expected Hello (0), got message type " + type;
                    return rep;
                }
                if (payload.Length != 120)
                {
                    rep.Win32Error = ERROR_INVALID_DATA;
                    rep.Error = "Hello payload size " + payload.Length + " != 120";
                    return rep;
                }
                LocanoHelloInfo hello = ParseHello(payload);
                rep.Hello = hello;
                if (hello.ProtocolVersion != PROTOCOL_VERSION)
                {
                    rep.Win32Error = ERROR_INVALID_DATA;
                    rep.Error = "unsupported protocol version " + hello.ProtocolVersion;
                    return rep;
                }
                if (hello.MinClientVersion > PROTOCOL_VERSION)
                {
                    rep.Win32Error = ERROR_INVALID_DATA;
                    rep.Error = "probe requires client version >= " + hello.MinClientVersion;
                    return rep;
                }
                rep.PidMatches = (targetPid == 0) || (hello.Pid == targetPid);
                if (!s.SendFrame(1, new byte[0], timeoutMs))
                {
                    rep.Win32Error = s.LastWin32Error;
                    rep.Error = "sending HelloAck: " + s.LastError;
                    return rep;
                }
                rep.HandshakeCompleted = true;
                rep.HandshakeVerified = rep.HandshakeCompleted && rep.PidMatches;

                // --- Diagnostics before / baseline -------------------------
                if (!s.SendFrame(7, new byte[0], timeoutMs))
                {
                    rep.Win32Error = s.LastWin32Error;
                    rep.Error = "sending Diagnostics request: " + s.LastError;
                    return rep;
                }
                byte[] diagPayload;
                if (!ReadUntil(s, typesSeen, events, 7, timeoutMs, out diagPayload))
                {
                    rep.Win32Error = s.LastWin32Error;
                    rep.Error = "Diagnostics request failed: " + s.LastError;
                    return rep;
                }
                LocanoDiagInfo diag;
                string derr;
                if (!TryParseDiagnostics(diagPayload, out diag, out derr))
                {
                    rep.Win32Error = ERROR_INVALID_DATA;
                    rep.Error = derr;
                    return rep;
                }
                rep.DiagnosticsBefore = diag;

                // --- Optional capture configuration ------------------------
                if (enableCapture)
                {
                    rep.CaptureConfigRequested = true;
                    byte[] cfg = BuildCaptureConfig(captureMaxBytes);
                    if (!s.SendFrame(3, cfg, timeoutMs))
                    {
                        rep.CaptureError = "sending CaptureConfig: " + s.LastError;
                    }
                    else
                    {
                        byte[] statusPayload;
                        if (!ReadUntil(s, typesSeen, events, 4, timeoutMs, out statusPayload))
                        {
                            rep.CaptureError = "waiting for CaptureStatus: " + s.LastError;
                        }
                        else if (statusPayload.Length != 32)
                        {
                            rep.CaptureError = "CaptureStatus payload size " + statusPayload.Length + " != 32";
                        }
                        else
                        {
                            int captured = BitConverter.ToInt32(statusPayload, 0);
                            int dropped = BitConverter.ToInt32(statusPayload, 4);
                            int enabled = BitConverter.ToInt32(statusPayload, 8);
                            int pending = BitConverter.ToInt32(statusPayload, 12);
                            ulong sent = BitConverter.ToUInt64(statusPayload, 16);
                            ulong generated = BitConverter.ToUInt64(statusPayload, 24);
                            rep.CaptureConfigApplied = true;
                            rep.CaptureEnabled = (enabled == 1);
                            rep.CaptureStatus = "tensors_captured=" + captured + " events_dropped=" + dropped +
                                " capture_enabled=" + enabled + " pending_events=" + pending +
                                " events_sent=" + sent + " events_generated=" + generated;
                        }
                    }
                }

                // --- Sample real TensorEvent messages ----------------------
                long sampleMs = (long)Math.Max(0, sampleSeconds) * 1000L;
                sampleSw.Start();
                int wanted = maxEvents < 0 ? 0 : maxEvents;
                while (wanted > 0 && events.Count < wanted)
                {
                    long remaining = sampleMs - sampleSw.ElapsedMilliseconds;
                    if (remaining <= 0)
                    {
                        rep.SampleTimedOut = true;
                        break;
                    }
                    int etype;
                    byte[] body;
                    if (!s.RecvFrame((int)remaining, out etype, out body))
                    {
                        if (s.LastWin32Error == ERROR_TIMEOUT)
                        {
                            rep.SampleTimedOut = true;
                            rep.SamplingNote = "no message arrived within the sample window";
                        }
                        else
                        {
                            rep.SampleReadError = s.LastWin32Error;
                            rep.SamplingNote = "sample read failed: " + s.LastError;
                        }
                        break;
                    }
                    typesSeen.Add(etype);
                    if (etype == 2 && body.Length == EVENT_SIZE)
                    {
                        LocanoEventInfo ev;
                        string eerr;
                        if (TryParseEvent(body, out ev, out eerr)) events.Add(ev);
                        else rep.SamplingNote = "dropped malformed TensorEvent: " + eerr;
                    }
                    else if (etype == 4 && body.Length == 32)
                    {
                        int cap = BitConverter.ToInt32(body, 0);
                        int drp = BitConverter.ToInt32(body, 4);
                        int ena = BitConverter.ToInt32(body, 8);
                        int pnd = BitConverter.ToInt32(body, 12);
                        rep.CaptureStatus = "tensors_captured=" + cap + " events_dropped=" + drp +
                            " capture_enabled=" + ena + " pending_events=" + pnd +
                            " events_sent=" + BitConverter.ToUInt64(body, 16) +
                            " events_generated=" + BitConverter.ToUInt64(body, 24);
                    }
                }
                sampleSw.Stop();

                // --- Diagnostics after sampling ----------------------------
                byte[] diagPayload2;
                if (s.SendFrame(7, new byte[0], timeoutMs) &&
                    ReadUntil(s, typesSeen, events, 7, timeoutMs, out diagPayload2))
                {
                    LocanoDiagInfo diag2;
                    string derr2;
                    if (TryParseDiagnostics(diagPayload2, out diag2, out derr2))
                    {
                        rep.DiagnosticsAfter = diag2;
                    }
                }

                // Close only this diagnostic connection (server stays alive).
                if (s.SendFrame(5, new byte[0], 500)) rep.ShutdownSent = true;
            }
            catch (Exception ex)
            {
                if (rep.Error.Length == 0) rep.Error = "unexpected exception: " + ex.Message;
                if (rep.Win32Error == 0) rep.Win32Error = ERROR_INVALID_DATA;
            }
            finally
            {
                LocanoDiagInfo effective = rep.DiagnosticsAfter != null ? rep.DiagnosticsAfter : rep.DiagnosticsBefore;
                rep.InterceptionObserved = effective != null &&
                    (effective.Flags & (1u << 7)) != 0;
                rep.Events = events.ToArray();
                rep.EventsObserved = events.Count;
                rep.TensorEventsReceivedByClient = events.Count > 0;
                rep.MessageTypesSeen = typesSeen.ToArray();
                rep.SamplingElapsedMs = sampleSw.ElapsedMilliseconds;
            }
        }
        return rep;
    }
}
'@

if (-not ("LocanoProbePipe" -as [type])) {
    Add-Type -TypeDefinition $csharpSource -Language CSharp -ErrorAction Stop
}

# ---------------------------------------------------------------------------
# Report helpers
# ---------------------------------------------------------------------------
$script:Warnings = New-Object System.Collections.Generic.List[string]
$script:Errors = New-Object System.Collections.Generic.List[string]

function Add-Warning([string]$message) { $script:Warnings.Add($message) | Out-Null }
function Add-Error([string]$message) { $script:Errors.Add($message) | Out-Null }

# ---------------------------------------------------------------------------
# Simple, reliable JSON serializer (avoids ConvertTo-Json hangs on nested
# OrderedDictionary / C#-type object graphs). Handles hashtables, arrays,
# strings, numbers, booleans, nulls, and reflects over public properties of
# arbitrary .NET objects.
# ---------------------------------------------------------------------------
function Escape-JsonString([string]$s) {
    $b = New-Object System.Text.StringBuilder
    $bs = [char]92   # backslash char, works in PowerShell 5.1 switch
    foreach ($ch in $s.ToCharArray()) {
        switch ($ch) {
            '"'  { $b.Append('\"') | Out-Null }
            $bs  { $b.Append('\\') | Out-Null }
            "`n" { $b.Append('\n') | Out-Null }
            "`r" { $b.Append('\r') | Out-Null }
            "`t" { $b.Append('\t') | Out-Null }
            "`b" { $b.Append('\b') | Out-Null }
            "`f" { $b.Append('\f') | Out-Null }
            default {
                $u = [uint16]$ch
                if ($u -lt 0x20) { $b.Append('\u') | Out-Null; $b.Append($u.ToString("x4")) | Out-Null }
                else { $b.Append($ch) | Out-Null }
            }
        }
    }
    return $b.ToString()
}

function ConvertTo-LocanoJson {
    param(
        $InputObject,
        [int]$Depth = 12,
        [int]$CurrentDepth = 0
    )
    if ($CurrentDepth -ge $Depth) { return "null" }
    if ($null -eq $InputObject) { return "null" }
    if ($InputObject -is [string]) { return '"' + (Escape-JsonString $InputObject) + '"' }
    if ($InputObject -is [bool]) { return [string]$InputObject.ToString().ToLower() }
    # Numeric types (incl. UInt64/ulong which PowerShell 5.1 lacks as a type literal)
    if ($InputObject -is [int] -or $InputObject -is [long] -or $InputObject -is [uint32] -or $InputObject -is [uint64] -or $InputObject -is [double] -or $InputObject -is [decimal] -or $InputObject -is [byte] -or $InputObject -is [int16] -or $InputObject -is [int64] -or $InputObject -is [uint16] -or $InputObject -is [uint16] -or $InputObject -is [single]) {
        return [string]$InputObject
    }
    # Dictionary / hashtable / ordered dictionary
    if ($InputObject -is [System.Collections.IDictionary]) {
        $entries = New-Object System.Collections.Generic.List[string]
        foreach ($key in $InputObject.Keys) {
            $val = $InputObject[$key]
            $k = if ($key -is [string]) { '"' + (Escape-JsonString $key) + '"' } else { [string]$key }
            $entries.Add($k + ':' + (ConvertTo-LocanoJson -InputObject $val -Depth $Depth -CurrentDepth ($CurrentDepth + 1))) | Out-Null
        }
        return '{' + ($entries -join ',') + '}'
    }
    # Enumerable (arrays, lists) - but not strings or dictionaries
    if ($InputObject -is [System.Collections.IEnumerable]) {
        $entries = New-Object System.Collections.Generic.List[string]
        foreach ($item in $InputObject) {
            $entries.Add((ConvertTo-LocanoJson -InputObject $item -Depth $Depth -CurrentDepth ($CurrentDepth + 1))) | Out-Null
        }
        return '[' + ($entries -join ',') + ']'
    }
    # Arbitrary .NET object: reflect over public properties AND fields
    $props = [ordered]@{}
    foreach ($prop in $InputObject.GetType().GetProperties([System.Reflection.BindingFlags]'Public,Instance')) {
        try { $props[$prop.Name] = $prop.GetValue($InputObject) } catch { $props[$prop.Name] = $null }
    }
    foreach ($field in $InputObject.GetType().GetFields([System.Reflection.BindingFlags]'Public,Instance')) {
        try { $props[$field.Name] = $field.GetValue($InputObject) } catch { $props[$field.Name] = $null }
    }
    return (ConvertTo-LocanoJson -InputObject $props -Depth $Depth -CurrentDepth ($CurrentDepth + 1))
}

function Get-FileSha256Hex([string]$Path) {
    try {
        return (Get-FileHash -LiteralPath $Path -Algorithm SHA256 -ErrorAction Stop).Hash.ToLowerInvariant()
    } catch {
        return $null
    }
}

function Get-PeMachine([string]$Path) {
    try {
        $fs = [System.IO.File]::Open($Path, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, [System.IO.FileShare]::ReadWrite)
        try {
            $br = New-Object System.IO.BinaryReader($fs)
            if ($br.ReadUInt16() -ne 0x5A4D) { return "unknown" }
            $fs.Position = 0x3C
            $peOffset = $br.ReadInt32()
            $fs.Position = $peOffset
            if ($br.ReadUInt32() -ne 0x00004550) { return "unknown" }
            $machine = $br.ReadUInt16()
            switch ($machine) {
                0x8664 { return "x64" }
                0x014C { return "x86" }
                0xAA64 { return "arm64" }
                default { return ("0x{0:X4}" -f $machine) }
            }
        } finally {
            $fs.Dispose()
        }
    } catch {
        return "unknown"
    }
}

function Get-FileRecord([string]$Path, [long]$MaxHashBytes = 67108864) {
    $rec = [ordered]@{
        path = $Path
        exists = $false
        size_bytes = $null
        sha256 = $null
        hash_skipped_reason = $null
        file_version = $null
        product_version = $null
        pe_machine = $null
    }
    try {
        if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { return $rec }
        $item = Get-Item -LiteralPath $Path -ErrorAction Stop
        $rec.exists = $true
        $rec.size_bytes = $item.Length
        if ($item.Length -le $MaxHashBytes) {
            $rec.sha256 = Get-FileSha256Hex $Path
        } else {
            $rec.hash_skipped_reason = "file larger than $MaxHashBytes bytes"
        }
        try {
            $vi = [System.Diagnostics.FileVersionInfo]::GetVersionInfo($Path)
            $rec.file_version = $vi.FileVersion
            $rec.product_version = $vi.ProductVersion
        } catch { }
        if ($Path -match '\.(dll|exe)$') { $rec.pe_machine = Get-PeMachine $Path }
    } catch {
        $rec.exists = $false
    }
    return $rec
}

function Get-TargetProcess {
    if ($ProcessId -gt 0) {
        return Get-Process -Id $ProcessId -ErrorAction SilentlyContinue
    }
    $name = $ProcessName
    if ($name -match '\.exe$') { $name = $name.Substring(0, $name.Length - 4) }
    $matches = @(Get-Process -Name $name -ErrorAction SilentlyContinue)
    if ($matches.Count -gt 1) {
        Add-Warning ("Multiple {0} processes found (PIDs: {1}); using the first. Pass -ProcessId to select one." -f $name, (($matches | ForEach-Object { $_.Id }) -join ', '))
    }
    if ($matches.Count -gt 0) { return $matches[0] }
    return $null
}

function Get-ProcessSummary($Process) {
    $summary = [ordered]@{
        found = $true
        pid = $Process.Id
        name = $Process.ProcessName
        path = $null
        path_source = $null
        start_time = $null
        responding = $null
        file_version = $null
        product_version = $null
        pe_machine = $null
    }
    try { $summary.start_time = $Process.StartTime.ToUniversalTime().ToString("o") } catch { }
    try { $summary.responding = $Process.Responding } catch { }
    $path = $null
    try { $path = $Process.Path } catch { }
    if (-not $path) {
        try { $path = $Process.MainModule.FileName; $summary.path_source = "MainModule" } catch { }
    } else {
        $summary.path_source = "Process.Path"
    }
    if (-not $path) {
        try {
            $cim = Get-CimInstance Win32_Process -Filter ("ProcessId = {0}" -f $Process.Id) -ErrorAction Stop
            if ($cim -and $cim.ExecutablePath) { $path = $cim.ExecutablePath; $summary.path_source = "Win32_Process" }
        } catch { }
    }
    $summary.path = $path
    if ($path) {
        try {
            $vi = [System.Diagnostics.FileVersionInfo]::GetVersionInfo($path)
            $summary.file_version = $vi.FileVersion
            $summary.product_version = $vi.ProductVersion
        } catch { }
        $summary.pe_machine = Get-PeMachine $path
    }
    return $summary
}

function Get-ProcessModules($Process) {
    $all = New-Object System.Collections.Generic.List[object]
    $detailed = New-Object System.Collections.Generic.List[object]
    try {
        $mods = $Process.Modules
        foreach ($m in $mods) {
            $name = $m.ModuleName
            $path = $null
            try { $path = $m.FileName } catch { }
            $all.Add([ordered]@{ name = $name; path = $path }) | Out-Null
            if ($name -match '^(llama|ggml|locano)') {
                $detailed.Add((Get-FileRecord $path)) | Out-Null
            }
        }
    } catch {
        Add-Warning ("Could not enumerate process modules: {0}" -f $_.Exception.Message)
    }
    $names = @()
    foreach ($item in $all) { $names += [string]$item['name'] }
    return [ordered]@{
        count = $all.Count
        names = $names
        notable = @($detailed.ToArray())
    }
}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
$generated = [DateTime]::UtcNow.ToString("o")
$report = [ordered]@{
    schema = 1
    tool = "diagnose_locano_probe"
    generated_utc = $generated
    pipe_name = $PipeName
    target_process = [ordered]@{ found = $false }
    modules = [ordered]@{ count = 0; names = @(); notable = @() }
    runtime_files = @()
    pipe = $null
    health = [ordered]@{
        process_found = $false
        pipe_reachable = $false
        handshake_verified = $false
        diagnostics_received = $false
        interception_observed = $false
        tensor_events_observed_by_client = $false
        active_flags = @()
        probe_state = $null
    }
    identity_checks = [ordered]@{}
    log = [ordered]@{ path = $null; exists = $false; size_bytes = $null; last_write_time = $null; tail = @() }
    verdict = [ordered]@{ exit_code = 1; summary = "" }
    warnings = @()
    errors = @()
}

$exitCode = 1
try {
    if ($TimeoutMs -lt 1) { $TimeoutMs = 1 }
    if ($SampleSeconds -lt 0) { $SampleSeconds = 0 }
    if ($MaxEvents -lt 0) { $MaxEvents = 0 }

    $proc = Get-TargetProcess
    if ($null -eq $proc) {
        Add-Error ("Target process not found (ProcessId={0}, ProcessName='{1}')." -f $ProcessId, $ProcessName)
    } else {
        $procSummary = Get-ProcessSummary $proc
        $report.target_process = $procSummary
        $report.health.process_found = $true

        $report.modules = Get-ProcessModules $proc

        # On-disk runtime files.
        $runtimeRecords = New-Object System.Collections.Generic.List[object]
        if ($RuntimeDir -and (Test-Path -LiteralPath $RuntimeDir -PathType Container)) {
            $patterns = @('ggml-base.dll', 'ggml-base-orig.dll', 'ggml.dll', 'ggml-cpu*.dll', 'ggml-cuda.dll', 'llama-server.exe', 'llama.dll', 'llama-server-impl.dll', 'locano_probe.dll', 'locano_probe.pdb')
            $seen = New-Object System.Collections.Generic.HashSet[string]
            foreach ($pattern in $patterns) {
                foreach ($f in @(Get-ChildItem -LiteralPath $RuntimeDir -Filter $pattern -File -ErrorAction SilentlyContinue)) {
                    if ($seen.Add($f.FullName)) {
                        $runtimeRecords.Add((Get-FileRecord $f.FullName)) | Out-Null
                    }
                }
            }
        } else {
            Add-Warning ("Runtime directory not found: {0}" -f $RuntimeDir)
        }
        $report.runtime_files = $runtimeRecords.ToArray()

        # Real pipe connection, handshake, diagnostics and sampling.
        $pipeReport = [LocanoProbePipe]::Run(
            $PipeName,
            [uint32]$proc.Id,
            [int]$TimeoutMs,
            [int]$SampleSeconds,
            [int]$MaxEvents,
            [bool]$EnableCapture.IsPresent,
            [int]$CaptureMaxBytes
        )
        $report.pipe = $pipeReport
        $report.health.pipe_reachable = [bool]$pipeReport.Connected
        $report.health.handshake_verified = [bool]$pipeReport.HandshakeVerified
        $report.health.diagnostics_received = ($null -ne $pipeReport.DiagnosticsBefore)
        $report.health.interception_observed = [bool]$pipeReport.InterceptionObserved
        $report.health.tensor_events_observed_by_client = [bool]$pipeReport.TensorEventsReceivedByClient

        $effectiveDiag = $pipeReport.DiagnosticsAfter
        if ($null -eq $effectiveDiag) { $effectiveDiag = $pipeReport.DiagnosticsBefore }
        if ($null -ne $effectiveDiag) {
            $report.health.active_flags = @($effectiveDiag.ActiveFlags)
            $report.health.probe_state = $effectiveDiag.StateName
        }

        if (-not $pipeReport.Connected) {
            Add-Error ("Pipe connection failed: Win32 error {0} - {1}" -f $pipeReport.Win32Error, $pipeReport.Error)
        } elseif (-not $pipeReport.HandshakeCompleted) {
            Add-Error ("Pipe handshake failed: {0}" -f $pipeReport.Error)
        } elseif ($null -eq $pipeReport.DiagnosticsBefore) {
            Add-Error ("Diagnostics request failed: {0}" -f $pipeReport.Error)
        } elseif (-not $pipeReport.PidMatches) {
            Add-Error ("Pipe Hello PID {0} does not match target process PID {1}" -f $pipeReport.Hello.Pid, $proc.Id)
        }
        if ($pipeReport.Error -and $pipeReport.HandshakeCompleted -and $null -ne $pipeReport.DiagnosticsBefore -and $pipeReport.Error.Length -gt 0) {
            Add-Warning ("Pipe note: {0}" -f $pipeReport.Error)
        }
        if ($pipeReport.CaptureConfigRequested -and -not $pipeReport.CaptureConfigApplied) {
            Add-Warning ("Capture configuration was not applied: {0}" -f $pipeReport.CaptureError)
        }
        if ($pipeReport.SamplingNote) { Add-Warning ("Event sampling: {0}" -f $pipeReport.SamplingNote) }
        if ($pipeReport.Connected -and $pipeReport.HandshakeVerified -and $null -ne $pipeReport.DiagnosticsBefore) {
            if (-not $pipeReport.InterceptionObserved) {
                Add-Warning "No GGML interception has been observed yet by the probe in this process (run an inference request through the scheduler first). The handshake/diagnostics alone are not proof of interception."
            }
            if (-not $pipeReport.TensorEventsReceivedByClient) {
                Add-Warning "No TensorEvent messages were received during the sample window (capture may be disabled in the running application, or no inference was running)."
            }
        }

        # Identity verification against diagnostics.
        $diag = $pipeReport.DiagnosticsBefore
        $loadedBase = @($report.modules.notable | Where-Object { $_.path -and ($_.path -like '*\ggml-base.dll') })
        $loadedOrig = @($report.modules.notable | Where-Object { $_.path -and ($_.path -like '*\ggml-base-orig.dll') })
        $identity = [ordered]@{
            diagnostics_proxy_path = $null
            diagnostics_proxy_sha256 = $null
            diagnostics_original_path = $null
            diagnostics_original_sha256 = $null
            loaded_ggml_base_path = if ($loadedBase.Count -gt 0) { $loadedBase[0].path } else { $null }
            loaded_ggml_base_sha256 = if ($loadedBase.Count -gt 0) { $loadedBase[0].sha256 } else { $null }
            loaded_ggml_base_orig_path = if ($loadedOrig.Count -gt 0) { $loadedOrig[0].path } else { $null }
            loaded_ggml_base_orig_sha256 = if ($loadedOrig.Count -gt 0) { $loadedOrig[0].sha256 } else { $null }
            loaded_ggml_base_matches_diagnostics_proxy = $false
            loaded_ggml_base_orig_matches_diagnostics_original = $false
            diagnostics_proxy_sha_equals_original_sha = $false
        }
        if ($null -ne $diag) {
            $identity.diagnostics_proxy_path = $diag.ProxyPath
            $identity.diagnostics_proxy_sha256 = $diag.ProxySha256
            $identity.diagnostics_original_path = $diag.OriginalPath
            $identity.diagnostics_original_sha256 = $diag.OriginalSha256
            if ($identity.loaded_ggml_base_sha256 -and $diag.ProxySha256) {
                $identity.loaded_ggml_base_matches_diagnostics_proxy = ($identity.loaded_ggml_base_sha256 -eq $diag.ProxySha256)
            }
            if ($identity.loaded_ggml_base_orig_sha256 -and $diag.OriginalSha256) {
                $identity.loaded_ggml_base_orig_matches_diagnostics_original = ($identity.loaded_ggml_base_orig_sha256 -eq $diag.OriginalSha256)
            }
            if ($diag.ProxySha256 -and $diag.OriginalSha256) {
                $identity.diagnostics_proxy_sha_equals_original_sha = ($diag.ProxySha256 -eq $diag.OriginalSha256)
            }
            if ($identity.loaded_ggml_base_sha256 -and $diag.ProxySha256 -and -not $identity.loaded_ggml_base_matches_diagnostics_proxy) {
                Add-Warning "Loaded ggml-base.dll hash does not match the proxy SHA256 reported by the loaded probe."
            }
            if ($identity.loaded_ggml_base_orig_sha256 -and $diag.OriginalSha256 -and -not $identity.loaded_ggml_base_orig_matches_diagnostics_original) {
                Add-Warning "Loaded ggml-base-orig.dll hash does not match the original SHA256 reported by the loaded probe."
            }
        }
        $report.identity_checks = $identity

        # Probe log file.
        $logPath = $null
        if ($null -ne $diag -and $diag.LogPath) {
            $logPath = $diag.LogPath
        } else {
            $candidates = @()
            $envLocal = $env:LOCALAPPDATA
            if ($envLocal) { $candidates += (Join-Path $envLocal ("Locano\logs\locano-probe-{0}.log" -f $proc.Id)) }
            if ($procSummary.path) {
                $procDir = Split-Path -Parent $procSummary.path
                if ($procDir) { $candidates += (Join-Path $procDir ("locano-probe-{0}.log" -f $proc.Id)) }
            }
            foreach ($cand in $candidates) {
                if (Test-Path -LiteralPath $cand -PathType Leaf) { $logPath = $cand; break }
            }
            if (-not $logPath -and $candidates.Count -gt 0) { $logPath = $candidates[0] }
        }
        $report.log.path = $logPath
        if ($logPath -and (Test-Path -LiteralPath $logPath -PathType Leaf)) {
            $report.log.exists = $true
            try {
                $li = Get-Item -LiteralPath $logPath
                $report.log.size_bytes = $li.Length
                $report.log.last_write_time = $li.LastWriteTimeUtc.ToString("o")
                $report.log.tail = @(Get-Content -LiteralPath $logPath -Tail 10 -ErrorAction SilentlyContinue)
            } catch {
                Add-Warning ("Could not read probe log file: {0}" -f $_.Exception.Message)
            }
        } elseif ($logPath) {
            Add-Warning ("Probe log file not found at {0}" -f $logPath)
        }

        if ($report.health.process_found -and $report.health.pipe_reachable -and $report.health.handshake_verified -and $report.health.diagnostics_received) {
            $exitCode = 0
            $report.verdict.summary = "Probe reachable and handshake verified; interception_observed=$($report.health.interception_observed); tensor_events_observed=$($report.health.tensor_events_observed_by_client)."
        } else {
            $exitCode = 1
            $report.verdict.summary = "Probe not verified: process_found=$($report.health.process_found); pipe_reachable=$($report.health.pipe_reachable); handshake_verified=$($report.health.handshake_verified); diagnostics_received=$($report.health.diagnostics_received)."
        }
    }
} catch {
    Add-Error ("Unexpected diagnostic script error: {0} (at {1})" -f $_.Exception.Message, ($_.ScriptStackTrace -replace "`r?`n", " | "))
    $exitCode = 1
    $report.verdict.summary = "Diagnostic script failed: $($_.Exception.Message)"
}

$report.verdict.exit_code = $exitCode
$report.warnings = $script:Warnings.ToArray()
$report.errors = $script:Errors.ToArray()

$depth = 12
$json = ConvertTo-LocanoJson -InputObject $report -Depth $depth

if ($OutputJson) {
    try {
        $outFull = [System.IO.Path]::GetFullPath($OutputJson)
        $outDir = Split-Path -Parent $outFull
        if ($outDir -and -not (Test-Path -LiteralPath $outDir)) {
            New-Item -ItemType Directory -Path $outDir -Force | Out-Null
        }
        [System.IO.File]::WriteAllText($outFull, $json + [Environment]::NewLine, (New-Object System.Text.UTF8Encoding($false)))
        [Console]::Error.WriteLine(("JSON report written to {0}" -f $outFull))
    } catch {
        [Console]::Error.WriteLine(("WARNING: could not write -OutputJson file: {0}" -f $_.Exception.Message))
    }
}

Write-Output $json
exit $exitCode
