Decision: Models are defined, converted, trained, tested and run in Rust only, with Burn: on the CPU, or on any GPU with Vulkan or Metal through `wgpu`, integrated graphics included. No Python and no C++ runtime. A published model is used by loading its weights into a Rust definition of it, or by distilling it into a smaller model written here.

Why: One language, one toolchain and one set of dependency rules across Melete, Pieria and the models. Burn both trains and runs models, so the code that makes a model is the code that runs it, and `wgpu` reaches the integrated graphics a NAS has without any vendor's library.

Date: 2026-12-07
