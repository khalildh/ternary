# Wider recurrent wire VM on Metal

`examples/wire/vm_native.tern` executes an existing `vm.Prog` step circuit on
Metal. Program state, sparse trit ReGLU evaluation, two-stage integer-softmax
memory reads, write history, overflow checks, fuel and halt decisions all remain
inside one bounded GPU dispatch. The CPU builds the program and initial buffers
before dispatch, then can inspect the result afterward.

This is an experimental serial correctness baseline. It has no throughput claim
and is not yet a registered skill called by the language model. It does not
replace the existing smaller token-program `tfs.vm` interpreter.

```tern
import vm_progs as V
import vm_native as N

let program = V.gcd_prog()
let machine = N.create(program, [462, 1071], [], 128, 0)
N.run(machine)
assert(machine.control[0] == 1, "program did not halt")
assert(machine.state[0] == 21, "incorrect result")
```

Compile this with the wire examples on `TERN_PATH`; use the interpreter to
simulate the kernel and a native binary for actual Metal execution.

The compiler packs each layer's sparse left/gate trit coefficients, constants,
state/next-state wires, read-head descriptors and write descriptors into a
version1 integer artifact tensor. Runtime connections are only -1/+1. Memory
stores full int64 values rather than passing them through the smaller token
engine's int32 attention output. Reads first mask matching address scores using
integer exponentiation, then select the unique surviving key step through a
second exponentiation. The runner checks that exactly one row survives; only
then is the normalized weight exactly one. This specialization is specific to
the VM's proved exact memory heads, and does not replace general soft attention
with argmax.

Current bounds are1,000,000 wires,4,096 steps,1,048,576 history rows and a bounded
address space up to2^24 cells. These are allocation/step limits rather than a
performance guarantee. Each call owns independent state/history/trace tensors.
A completed call is a no-op if dispatched again.

`control` contains `[status, steps, history_rows, reads, trace_rows, budget,
history_capacity]`. Status0 is pending,1 halted,2 fuel exhausted,3 checked
overflow,4 history capacity and5 an inexact attention read. Program traps retain
the VM's existing error/info fields in the returned state.

Source programs still compile **offline** using `vmc`. The compiler specializes
one fixed recurrent step net to that program; it is not a universal source
parser or arbitrary-program interpreter stored in transformer activations.
The source proof fixture builds a program using a captured closure and recursive
function, then checks its GPU execution against the existing VM reference.
Its actual output integers are8 and10.

Focused validation:

- Eleven kernel-simulator cases match reference state, every trace row and final
  memory. They include subtraction GCD, Fibonacci, values above2^53, memory
  sorting, histogram reads through reads, the wider18-op ISA, invalid reads,
  checked overflow, zero/fixed fuel and key steps starting at10^14.
- The same eleven cases passed on actual Metal in1.86s including harness work.
- The source closure/recursion fixture also passed on Metal. Its separately
  guarded process completed in4.02s with minimum67%free memory.
- Both Tern fixtures typecheck. Python only orchestrates pytest/native processes;
  the source compiler, runtime and semantic assertions are written in Tern.

Local source-proof logs are `build/stage1/wider_vm/source/`. Full-model invocation,
typed protected result projection, capability registration and learned routing
remain subsequent integration work.
