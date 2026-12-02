// A DELIBERATELY NON-COMPLIANT fixture for tools/lint/drift_guards.py (switch_keeps_its_layers): an arm_switch with its
// layers gone. Not compiled.
#pragma once

template <class ArmSet, class Body>
inline void arm_switch(const typename ArmSet::Key& k, Body&& body) {
  ArmSet::visit(k, body);
}
