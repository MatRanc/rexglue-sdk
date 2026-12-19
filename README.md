> [!CAUTION]
> ReXGlue is in early development. Expect things to break and the public API to change between releases.

> [!NOTE]
> ## About this fork
>
> This fork carries fixes and macOS performance work that upstream ReXGlue cannot merge.
> Upstream's [contributing guide](https://github.com/rexglue/rexglue-sdk/blob/development/docs/site/pages/contributing.md#ai-policy)
> declines any commit written or co-written with AI, and this work was made with AI help.
> That is upstream's call to make, and we respect it. We also think it is a mistake:
> it leaves working fixes spread across forks, where every project that needs them has
> to find them and port them again.
>
> So here they are, in the open. They are on the `nfsmw-v011` branch, based on v0.11.0,
> and they were tested with Need for Speed: Most Wanted (2012) on an Apple M1 (MoltenVK). Anyone may
> inspect, test, or take them.
>
> **Fixes (apply to all platforms unless noted)**
> - `215055fb` codegen: a later `addi` was added again to a jump-table or base address
>   whose low half was already applied.
> - `2c1e0b14` gpu (Vulkan): the 4x MSAA depth fast resolve read the wrong samples for
>   pixels 20–23 of each tile, which put garbage into depth at 1x.
> - `db805e5f` memory (macOS, Linux): unlink the guest-memory shm object right after
>   creating it, so a crash does not leave it behind.
> - `a5dbe319` kernel: find a recompiled module loaded by a relative path. Upstream has
>   since fixed this its own way (`4dd9c9c1`).
>
> **Performance**
> - `744ac4a9` `gpu.xenos.vertex_shader_contraction` (opt-in): drops NoContraction
>   from vertex shaders. On MoltenVK it made every vertex-shader multiply and add a
>   non-inlined `optnone` call. About +25% fps on M1.
> - `744ac4a9` direct resolve: 8888 color and D24 depth resolves are written straight
>   into the texture that owns the memory, by compute. Aliased memory is written through.
> - `744ac4a9` `gpu.vulkan.hoist_texture_loads`: texture untiles move out of render
>   passes to the hoist point, so they no longer break the pass.
> - `3fe2e44e`, `4a9d5442`, `760fafdf`: bulk type-0 register writes, a lock-free
>   shared-memory validity check, and one memcpy per run of used float constants.
>
> **Diagnostics:** `f489d1d8` logs a `WAIT_REG_MEM` that stays unsatisfied for over 3 s, and `13212174` logs the draw
> count for each primitive type.
>
> **Ported from others** (fixes that live in independent forks because they don't land upstream):
> - `661fa84f` tight render areas: Jenaro Ramirez, [jenaror/rexglue-sdk](https://github.com/jenaror/rexglue-sdk) `a39feba9`
>   (Deadly Premonition macOS), plus our fix for passes that begin with a clear. MW2012 on M1: 31 -> 36 fps.
> - `gpu.xenos.guest_fps_limit`: Gustavo Garcia, [ElGuslml/rexglue-sdk](https://github.com/ElGuslml/rexglue-sdk) `5c8a347a`.
> - `9b8f1dde` (rexglue-sdk#533 by @datamothra), `5f4916b0`
> (rexglue-sdk#540 by @im-tyler and #529 by @wolfiesch, both closed upstream), and `0a3df412` (FH1-ReImagined SDK patches 0080 and 0049). Credit
> belongs to their authors.
>
> `744ac4a9` still contains temporary profiling toggles (`/tmp/mw_skip`), which do nothing by default.

<h1 align="center">
  <br>
  <a href="https://github.com/rexglue/rexglue-sdk">
    <img src="https://github.com/rexglue/rexglue-media/blob/main/ReX_Banner.png" alt="ReXGlue banner">
  </a>
  <br>
  <br>
  <a href="https://discord.gg/CNTxwSNZfT">
    <img src="https://img.shields.io/badge/Discord-Join%20Server-5865F2?logo=discord&logoColor=white" alt="Discord">
  </a>
  <a href="https://github.com/rexglue/rexglue-sdk/stargazers">
    <img src="https://img.shields.io/github/stars/rexglue/rexglue-sdk" alt="rexglue-sdk stargazers">
  </a>
</h1>

ReXGlue recompiles Xbox 360 PowerPC code into C++ ahead of time, so it runs natively on modern platforms instead of through an interpreter or JIT. It builds on the work of [Xenia](https://github.com/xenia-project), the Xbox 360 emulator, and takes its approach from [XenonRecomp](https://github.com/hedge-dev/XenonRecomp) and [rexdex's recompiler](https://github.com/rexdex/recompiler).

## Documentation

Guides, the CLI reference and the API reference are at [docs.rexglue.com](https://docs.rexglue.com).

## Builds

| Channel | CI | Download |
| --- | --- | --- |
| Release | [![win-amd64](https://github.com/rexglue/rexglue-sdk/actions/workflows/build-win-amd64.yaml/badge.svg)](https://github.com/rexglue/rexglue-sdk/actions/workflows/build-win-amd64.yaml) [![linux-amd64](https://github.com/rexglue/rexglue-sdk/actions/workflows/build-linux-amd64.yaml/badge.svg)](https://github.com/rexglue/rexglue-sdk/actions/workflows/build-linux-amd64.yaml) [![linux-arm64](https://github.com/rexglue/rexglue-sdk/actions/workflows/build-linux-arm64.yaml/badge.svg)](https://github.com/rexglue/rexglue-sdk/actions/workflows/build-linux-arm64.yaml) [![mac-amd64](https://github.com/rexglue/rexglue-sdk/actions/workflows/build-mac-amd64.yaml/badge.svg)](https://github.com/rexglue/rexglue-sdk/actions/workflows/build-mac-amd64.yaml) [![mac-arm64](https://github.com/rexglue/rexglue-sdk/actions/workflows/build-mac-arm64.yaml/badge.svg)](https://github.com/rexglue/rexglue-sdk/actions/workflows/build-mac-arm64.yaml) | [Latest stable](https://github.com/rexglue/rexglue-sdk/releases/latest) |
| Nightly | [![nightly](https://github.com/rexglue/rexglue-sdk/actions/workflows/nightly.yaml/badge.svg)](https://github.com/rexglue/rexglue-sdk/actions/workflows/nightly.yaml) | [Latest pre-release](https://github.com/rexglue/rexglue-sdk/releases?q=prerelease%3Atrue) |

Join the [Discord server](https://discord.gg/CNTxwSNZfT) for updates and to share what you make.

# **Disclaimer**
ReXGlue is not affiliated with nor endorsed by Microsoft or Xbox. It is an independent project created for educational and development purposes. All trademarks and copyrights belong to their respective owners. 

This project is not intended to promote piracy nor unauthorized use of copyrighted material. Any misuse of this software to endorse or enable this type of activity is strictly prohibited.


# Credits

## ReXGlue
- [Tom (crack)](https://github.com/tomcl7) - Project Founder and Lead
- [Rien (graine)](https://github.com/Graine25) - macOS Maintainer
- [Carlos Estrague (mrcmunir)](https://github.com/mrcmunir) - Linux / ARM64 Maintainer

The list above is not exhaustive. Thanks to everyone in the ReXGlue community who contributes code, files issues, tests builds, and keeps the project moving.

## Special Thank You
- [Project Xenia](https://github.com/xenia-project/xenia/tree/master/src/xenia) - Their invaluable work on Xbox 360 emulation laid the groundwork for ReXGlue's development. This project (and numerous others) would not exist without their hard work and dedication.
- [XenonRecomp](https://github.com/hedge-dev/XenonRecomp) - For pioneering the modern static recompilation approach for Xbox 360. Much of the codegen analysis logic and instruction translations are based on their work. Thank you!
- [rexdex's recompiler](https://github.com/rexdex/recompiler) - The OG static recompiler for Xbox 360. 
- Many others in the Xbox 360 homebrew and modding communities whose work and research have contributed to the collective knowledge that makes projects like this possible.
