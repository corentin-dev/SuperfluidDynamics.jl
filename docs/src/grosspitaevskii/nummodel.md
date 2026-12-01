# Numerical schemes

## Gross-Pitaevskii

### Imaginary time

```@docs
NumModelBackwardEuler
NumModelBackwardEulerNoPrecond
NumModelCrankNicolson
NumModelCrankNicolsonQuasiNewton
```

### Real time

```@docs
NumModelSplit1
NumModelSplit2
NumModelCrankNicolsonT
NumModelCrankNicolsonQuasiNewtonT
NumModelGPRK
```

`NumModelGPRK` is the **explicit** Runge-Kutta integrator (RK1/RK2/RK4, port of
the reference `GP_RK4`), as opposed to the implicit/splitting schemes above.

## Dealiasing

Only `NumModelGPRK` filters, and it is opt-in per position:
`filter = :product` (the default) filters the nonlinear **term** inside each stage,
`:solution` filters the **state** after each step, `:none` filters nothing.

`NumModelSplit1` and `NumModelSplit2` do **not** dealias, and that is intentional: the
time-splitting schemes of the reference GPS implementation are called without its
`flag_cutoff`, so the port does not filter either. The same holds for
`NumModelCrankNicolson`, `NumModelCrankNicolsonQuasiNewton`,
`NumModelCrankNicolsonT`, `NumModelBackwardEuler` and `NumModelExternalVelocity`,
which filter nothing; here the reference applies its cutoff to the state.

### External velocity

```@docs
NumModelExternalVelocity
```
