// MaaFramework's plugin API v1. The cache lives in the host, not in MaaAgentServer.
#include <MaaFramework/Global/MaaGlobal.h>
#include <MaaFramework/MaaMsg.h>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>

static bool debug_requested()
{
    char* value = nullptr;
    size_t length = 0;
    if (_dupenv_s(&value, &length, "MAA_RESONANCE_DEBUG") != 0 || !value) return false;
    std::string flag(value);
    std::free(value);
    const char* spaces = " \t\r\n\f\v";
    flag.erase(0, flag.find_first_not_of(spaces));
    flag.erase(flag.find_last_not_of(spaces) + 1);
    for (char& c : flag) {
        if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
    }
    return flag == "1" || flag == "true" || flag == "yes" || flag == "on";
}

extern "C" MAA_DLL_EXPORT const char* GetPluginVersion() { return "1.0.0"; }
extern "C" MAA_DLL_EXPORT uint32_t GetApiVersion() { return 1; }

extern "C" MAA_DLL_EXPORT void OnTaskerEvent(void*, const char* message, const char*, void*)
{
    if (!message || std::strcmp(message, MaaMsg_Tasker_Task_Starting) != 0) {
        return;
    }
    // Task start precedes the first recognition. Only write the global once,
    // even if multiple instances start concurrently.
    static const bool configured = [] {
        size_t limit = 64;
        if (!MaaGlobalSetOption(MaaGlobalOption_RecoImageCacheLimit, &limit, sizeof(limit))) {
            std::fputs("MaaResonance: failed to configure recognition image cache\n", stderr);
            return false;
        }
        if (debug_requested()) {
            bool enabled = true;
            if (!MaaGlobalSetOption(MaaGlobalOption_DebugMode, &enabled, sizeof(enabled))) {
                std::fputs("MaaResonance: failed to enable debug mode\n", stderr);
                return false;
            }
        }
        return true;
    }();
    (void)configured;
}
