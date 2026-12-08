include_directories ("${PROJECT_SOURCE_DIR}/include" "${PROJECT_BINARY_DIR}/include")

add_executable (example-PionChargeFluctuations PionChargeFluctuations.cpp)
target_link_libraries (example-PionChargeFluctuations ThermalFIST)
set_property(TARGET example-PionChargeFluctuations PROPERTY FOLDER "examples/PionInteractions")
install (TARGETS example-PionChargeFluctuations RUNTIME DESTINATION ${PROJECT_BINARY_DIR}/bin/examples/PionInteractions)

add_executable (example-HadronicMeanField HadronicMeanField.cpp)
target_link_libraries (example-HadronicMeanField ThermalFIST)
set_property(TARGET example-HadronicMeanField PROPERTY FOLDER "examples/PionInteractions")
install (TARGETS example-HadronicMeanField RUNTIME DESTINATION ${PROJECT_BINARY_DIR}/bin/examples/PionInteractions)

add_executable (example-NeutronStars-ClausiusCSHRG-mesons NeutronStars-ClausiusCSHRG-mesons.cpp)
target_link_libraries (example-NeutronStars-ClausiusCSHRG-mesons ThermalFIST)
set_property(TARGET example-NeutronStars-ClausiusCSHRG-mesons PROPERTY FOLDER "examples/PionInteractions")
install (TARGETS example-NeutronStars-ClausiusCSHRG-mesons RUNTIME DESTINATION ${PROJECT_BINARY_DIR}/bin/examples/PionInteractions)
