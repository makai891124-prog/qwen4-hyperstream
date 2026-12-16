/- Lean 4 core. A node represents one prefix with a fixed draft, any EOS
   predicate and a finite target law of natural-number tickets. No model or
   sampler equivalence is assumed beyond using the same target draw. -/
namespace MtpDelivery

inductive Receipt where
  | accepted (token : Nat)
  | replay (token : Nat)

def verify (eos : Nat → Bool) (draft target : Nat) : Receipt :=
  if ((draft == target) && !(eos target)) then
    .accepted target
  else
    .replay target

def observe (eos : Nat → Bool) (token : Nat) : Option Nat :=
  if eos token then none else some token

-- Acceptance emits immediately. Replay reuses the target and performs
-- the outer decoder's EOS test before committing anything.
def resolve (eos : Nat → Bool) : Receipt → Option Nat
  | .accepted token => some token
  | .replay token => observe eos token

theorem sameOutcome (eos : Nat → Bool) (draft target : Nat) :
    resolve eos (verify eos draft target) = observe eos target := by
  unfold verify
  cases h : eos target <;> cases draft == target <;> try rfl
  unfold observe
  rw [h]
  rfl

-- Rejection must retain the exact target, even when the draft itself is EOS.
theorem mismatchReplays (eos : Nat → Bool) (draft target : Nat)
    (hne : (draft == target) = false) :
    verify eos draft target = .replay target := by
  unfold verify
  rw [hne]
  rfl

theorem terminalReplays (eos : Nat → Bool) (draft target : Nat)
    (stop : eos target = true) :
    verify eos draft target = .replay target := by
  unfold verify
  rw [stop]
  cases draft == target <;> rfl

def mass (event : Option Nat → Bool) (emit : Nat → Option Nat) :
    List (Nat × Nat) → Nat
  | [] => 0
  | (token, weight) :: rest =>
    (if event (emit token) then weight else 0) + mass event emit rest

-- No restriction on event, ties, ticket repetitions, draft or EOS set.
-- For a positive common total weight, dividing both sides by that same
-- total gives equality of the two observable probability distributions.
theorem sameEventMass (eos : Nat → Bool) (draft : Nat)
    (event : Option Nat → Bool) (tickets : List (Nat × Nat)) :
    mass event (fun target => resolve eos (verify eos draft target)) tickets =
      mass event (observe eos) tickets := by
  induction tickets with
  | nil => rfl
  | cons pair rest ih =>
    cases pair with
    | mk token weight =>
      rw [mass, mass, sameOutcome, ih]

#print axioms sameOutcome
#print axioms mismatchReplays
#print axioms terminalReplays
#print axioms sameEventMass

end MtpDelivery
