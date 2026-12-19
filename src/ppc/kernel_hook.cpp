#include <atomic>
#include <cstdlib>
#include <thread>
#include <format>
#include <string>

#include <rex/assert.h>
#include <rex/logging/log_category.h>
#include <rex/ppc/context.h>
#include <rex/ppc/hook.h>
#include <rex/ppc/kernel_hook.h>
#include <rex/ppc/recompiled_code.h>

namespace rex::ppc {

namespace {

std::atomic<const KernelHooks*> g_hooks{nullptr};
std::atomic<bool> g_null_call_is_noop{false};
std::atomic<u32> g_null_call_count{0};

const KernelHooks* GetHooks() {
  return g_hooks.load(std::memory_order_acquire);
}

u32 LoadGuestU32(const u8* base, u32 addr) {
  const u8* p = base + addr;
  return (u32(p[0]) << 24) | (u32(p[1]) << 16) | (u32(p[2]) << 8) | u32(p[3]);
}

void InvalidFunctionTrap(PPCContext& ctx, u8* base) {
  // Guest caller context: LR is the return address of the indirect call (the caller is the
  // function containing LR-4); the back chain gives the callers above it.
  std::string chain;
  if (base != nullptr) {
    u32 sp = ctx.r1.u32;
    for (int i = 0; i < 12 && sp >= 0x10000 && sp < 0xF0000000u; ++i) {
      const u32 back = LoadGuestU32(base, sp);
      if (back <= sp || back >= 0xF0000000u) break;
      chain += std::format(" {:08X}", LoadGuestU32(base, back - 8));
      sp = back;
    }
  }
  if (ctx.last_indirect_target == 0 && g_null_call_is_noop.load(std::memory_order_relaxed)) {
    const u32 n = g_null_call_count.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n <= 16 || (n & (n - 1)) == 0) {
      REXCPU_WARN("null guest call skipped (#{}): lr={:08X} r3={:08X} callers:{}", n, u32(ctx.lr),
                  ctx.r3.u32, chain);
    }
    ctx.r3.u64 = 0;
    return;
  }
  REXCPU_ERROR("invalid call: lr={:08X} ctr={:08X} r3={:08X} r4={:08X} r5={:08X} r11={:08X} "
               "r31={:08X} sp={:08X} callers:{}",
               u32(ctx.lr), ctx.ctr.u32, ctx.r3.u32, ctx.r4.u32, ctx.r5.u32, ctx.r11.u32,
               ctx.r31.u32, ctx.r1.u32, chain);
  REXCPU_FATAL("Call to invalid or unregistered function at guest address 0x{:08X}",
               ctx.last_indirect_target);
}

}  // namespace

namespace {
std::atomic<bool> g_guest_lock{false};
thread_local bool t_guest_lock_held = false;
const bool g_guest_lock_enabled = []() {
  const char* env = std::getenv("REX_GUEST_GLOBAL_LOCK");
  return !(env && env[0] == '0');
}();
}  // namespace

void GuestGlobalLockEnter() {
  if (!g_guest_lock_enabled || t_guest_lock_held) {
    return;
  }
  // TEMP stats: per thread entries and contended entries, logged every 2^22 entries.
  thread_local u64 t_enters = 0, t_contended = 0;
  ++t_enters;
  for (u32 spins = 0;; ++spins) {
    if (!g_guest_lock.load(std::memory_order_relaxed) &&
        !g_guest_lock.exchange(true, std::memory_order_acquire)) {
      if (spins) {
        ++t_contended;
      }
      break;
    }
    if (spins >= 64) {
      std::this_thread::yield();
    }
  }
  t_guest_lock_held = true;
  if (!(t_enters & ((u64(1) << 22) - 1))) {
    REXCPU_INFO("[guest-lock] thread {} entries {} contended {} ({:.2f}%)",
                std::hash<std::thread::id>()(std::this_thread::get_id()) & 0xFFFF, t_enters,
                t_contended, 100.0 * double(t_contended) / double(t_enters));
  }
}

void GuestGlobalLockLeave(u32 msr) {
  if (t_guest_lock_held && (msr & 0x8000u)) {
    t_guest_lock_held = false;
    g_guest_lock.store(false, std::memory_order_release);
  }
}

void SetNullCallIsNoop(bool enabled) {
  g_null_call_is_noop.store(enabled, std::memory_order_relaxed);
}

void SetKernelHooks(const KernelHooks* hooks) {
  g_hooks.store(hooks, std::memory_order_release);
}

BoundThread GetBoundThread() {
  const KernelHooks* hooks = GetHooks();
  if (hooks == nullptr || hooks->get_bound_thread == nullptr) {
    return {nullptr, nullptr};
  }
  return hooks->get_bound_thread();
}

PPCFunc* ResolveFunction(u32 guest_address) {
  const KernelHooks* hooks = GetHooks();
  if (hooks != nullptr && hooks->resolve_function != nullptr) {
    if (PPCFunc* func = hooks->resolve_function(guest_address)) {
      return func;
    }
  }
  return &InvalidFunctionTrap;
}

#ifndef NDEBUG
void detail::CheckHookContext(const PPCContext& ctx, const char* name) {
  const KernelHooks* hooks = GetHooks();
  if (hooks != nullptr && hooks->check_hook_context != nullptr) {
    hooks->check_hook_context(ctx, name);
  }
}
#endif

void detail::CheckBoundDetourLocalWrites(const char* name, const PPCContext& at_entry,
                                         const PPCContext& at_exit, std::atomic_flag& warned) {
  const KernelHooks* hooks = GetHooks();
  if (hooks != nullptr && hooks->check_bound_detour_local_writes != nullptr) {
    hooks->check_bound_detour_local_writes(name, at_entry, at_exit, warned);
  }
}

void detail::CheckBoundDetourArguments(const char* name, PPCFunc* host, u8 declared_gpr,
                                       u16 declared_fpr) {
  const KernelHooks* hooks = GetHooks();
  if (hooks != nullptr && hooks->check_bound_detour_arguments != nullptr) {
    hooks->check_bound_detour_arguments(name, host, declared_gpr, declared_fpr);
  }
}

}  // namespace rex::ppc
