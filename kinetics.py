"""Decomposition kinetics shared by pinn.py and the data generator.

Four lumped exothermic reactions of a Li-ion cell (Hatchard/Kim set), numbers taken from
Ostanek et al., J. Electrochem. Soc. 170, 090512 (2023), who collect them for an 18650
oven test (they cite Hatchard, JES 148, A755 (2001); Kim, J. Power Sources 170, 476 (2007);
Spotnitz and Franklin, J. Power Sources 113, 81 (2003)):

- Table I (reaction mechanisms and kinetic parameters): frequency factors A, activation
  energies Ea, initial conditions and the rate laws
- Table II (heat and mass generation): reaction enthalpy dh [J/g] and reactant mass m [g]

    reaction                  A [1/s]    Ea [kJ/mol]   dh [J/g]   m [g]
    SEI decomposition         1.667e15   135.08         257        8.08
    SEI regrowth (anode)      2.5e13     135.08        1714        8.08
    electrolyte               5.14e25    274            155        5.38
    cathode                   6.667e11   139.6          314       16.16

y_i is the remaining fraction: r_i = A_i exp(-Ea_i/RT) y_i, dy_i/dt = -r_i, q = sum H_i r_i
with H_i = dh_i m_i / V. Heat and consumption use the same r_i, so reaction i releases
exactly H_i (y_i(0) - y_i).

Where I differ from the paper:
- all reactions first order. Ostanek has an SEI thickness factor exp(t_SEI/0.033) in the
  regrowth and (1 - alpha) alpha (autocatalytic) in the cathode reaction
- cathode A is the original 6.667e11. Ostanek divide it by 1.2 (footnote of Table I) to fit
  their experiment, I did not fit anything
- SEI decomposition starts at 0.15 as in Hatchard. Table I of Ostanek lists 0.015 there,
  I could not tell if that is a typo, so check before relying on it
- V is the geometric 18 x 65 mm cylinder, my own number, not from the paper

With rho cp = 2e6 J/m3K the total heat of about 1e9 J/m3 gives an adiabatic temperature
rise of about 500 K.
"""

R_GAS = 8.314  # J/(mol K)

STAGES = ("SEI decomposition", "SEI regrowth", "electrolyte", "cathode")

# Table I
K0 = [1.667e15, 2.5e13, 5.14e25, 6.667e11]        # frequency factors [1/s]
E_ACT = [1.3508e5, 1.3508e5, 2.74e5, 1.396e5]     # activation energies [J/mol]

# Table II
_DH = [257.0, 1714.0, 155.0, 314.0]               # reaction enthalpies [J/g]
_MASS = [8.08, 8.08, 5.38, 16.16]                 # reactant masses [g]
_VOLUME = 1.65e-5                                 # pi * (9 mm)^2 * 65 mm = 18650 volume [m^3]

H_VOL = [dh * m / _VOLUME for dh, m in zip(_DH, _MASS)]  # heat per unit fraction [J/m^3]
# initial fractions: SEI-d 0.15 (Hatchard), SEI-r 0.75 and electrolyte 1.0 (Table I),
# cathode 1 - alpha_0 = 1 - 0.04 (Table I)
Y0 = [0.15, 0.75, 1.0, 0.96]
