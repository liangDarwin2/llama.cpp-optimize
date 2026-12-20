// Windows 10+: start this router and all its model workers in one private job.
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <tlhelp32.h>
#include <cstdio>
#include <vector>

static HANDLE stopping;

static BOOL WINAPI on_control(DWORD type) {
    if (type == CTRL_C_EVENT || type == CTRL_BREAK_EVENT || type == CTRL_CLOSE_EVENT) {
        SetEvent(stopping);
        return TRUE;
    }
    return FALSE;
}

static DWORD fail(const wchar_t * operation) {
    const DWORD error = GetLastError();
    fwprintf(stderr, L"router-launcher: %ls failed (Windows error %lu)\n", operation, error);
    return error ? error : 1;
}

// Holding a handle lets us detect termination of the cmd.exe running the BAT
// even when that process is killed without sending a console control event.
static HANDLE open_parent() {
    const HANDLE snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (snapshot == INVALID_HANDLE_VALUE) {
        return nullptr;
    }
    PROCESSENTRY32W entry{};
    entry.dwSize = sizeof(entry);
    DWORD parent_id = 0;
    for (BOOL ok = Process32FirstW(snapshot, &entry); ok; ok = Process32NextW(snapshot, &entry)) {
        if (entry.th32ProcessID == GetCurrentProcessId()) {
            parent_id = entry.th32ParentProcessID;
            break;
        }
    }
    CloseHandle(snapshot);
    HANDLE parent = OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, FALSE, parent_id);
    if (parent) {
        FILETIME parent_start{}, self_start{}, unused{};
        if (!GetProcessTimes(parent, &parent_start, &unused, &unused, &unused) ||
            !GetProcessTimes(GetCurrentProcess(), &self_start, &unused, &unused, &unused) ||
            CompareFileTime(&parent_start, &self_start) > 0) {
            CloseHandle(parent);
            SetLastError(ERROR_INVALID_HANDLE);
            return nullptr;
        }
    }
    return parent;
}

int wmain(int argc, wchar_t ** argv) {
    if (argc < 2) {
        fwprintf(stderr, L"Usage: router-launcher.exe executable [arguments...]\n");
        return 2;
    }
    // Forward the original argument spelling, including quoted paths and empty arguments.
    const wchar_t * tail = GetCommandLineW();
    bool quoted = false;
    while (*tail && (quoted || (*tail != L' ' && *tail != L'\t'))) {
        if (*tail == L'"') quoted = !quoted;
        ++tail;
    }
    while (*tail == L' ' || *tail == L'\t') ++tail;
    std::vector<wchar_t> command(tail, tail + lstrlenW(tail) + 1);

    HANDLE parent = open_parent();
    if (!parent) return fail(L"open BAT parent");
    HANDLE job = CreateJobObjectW(nullptr, nullptr); // non-inheritable
    if (!job) return fail(L"CreateJobObject");
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    if (!SetInformationJobObject(job, JobObjectExtendedLimitInformation, &limits, sizeof(limits))) {
        return fail(L"set job limits");
    }
    stopping = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (!stopping || !SetConsoleCtrlHandler(on_control, TRUE)) return fail(L"set shutdown handler");

    STARTUPINFOEXW si{};
    si.StartupInfo.cb = sizeof(si);
    STARTUPINFOW inherited{};
    GetStartupInfoW(&inherited);
    if (inherited.dwFlags & STARTF_USESTDHANDLES) {
        si.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
        si.StartupInfo.hStdInput  = GetStdHandle(STD_INPUT_HANDLE);
        si.StartupInfo.hStdOutput = GetStdHandle(STD_OUTPUT_HANDLE);
        si.StartupInfo.hStdError  = GetStdHandle(STD_ERROR_HANDLE);
    }
    SIZE_T bytes = 0;
    InitializeProcThreadAttributeList(nullptr, 1, 0, &bytes);
    std::vector<BYTE> storage(bytes);
    si.lpAttributeList = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(storage.data());
    if (!InitializeProcThreadAttributeList(si.lpAttributeList, 1, 0, &bytes) ||
        !UpdateProcThreadAttribute(si.lpAttributeList, 0, PROC_THREAD_ATTRIBUTE_JOB_LIST,
                                   &job, sizeof(job), nullptr, nullptr)) {
        return fail(L"prepare atomic job assignment");
    }
    PROCESS_INFORMATION child{};
    // Job membership is established at creation, before the router can spawn a worker.
    if (!CreateProcessW(argv[1], command.data(), nullptr, nullptr, TRUE, EXTENDED_STARTUPINFO_PRESENT,
                        nullptr, nullptr, &si.StartupInfo, &child)) {
        return fail(L"start router in job");
    }
    DeleteProcThreadAttributeList(si.lpAttributeList);
    CloseHandle(child.hThread);
    const HANDLE waits[] = {child.hProcess, parent, stopping};
    const DWORD why = WaitForMultipleObjects(3, waits, FALSE, INFINITE);
    DWORD code = 1;
    if (why == WAIT_OBJECT_0 || (why == WAIT_OBJECT_0 + 2 &&
            WaitForSingleObject(child.hProcess, 2000) == WAIT_OBJECT_0)) {
        GetExitCodeProcess(child.hProcess, &code);
    } else if (why == WAIT_OBJECT_0 + 2) {
        code = ERROR_CONTROL_C_EXIT;
    }
    CloseHandle(job); // includes any worker still unloading after its router exits
    CloseHandle(child.hProcess);
    CloseHandle(parent);
    return static_cast<int>(code);
}
