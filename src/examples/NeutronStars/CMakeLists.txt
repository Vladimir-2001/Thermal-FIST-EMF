include_directories ("${PROJECT_SOURCE_DIR}/include" "${PROJECT_BINARY_DIR}/include")

add_executable (example-NeutronStars-CSHRG NeutronStars-CSHRG.cpp)
target_link_libraries (example-NeutronStars-CSHRG ThermalFIST)
set_property(TARGET example-NeutronStars-CSHRG PROPERTY FOLDER "examples/NeutronStars")
install (TARGETS example-NeutronStars-CSHRG RUNTIME DESTINATION ${PROJECT_BINARY_DIR}/bin/examples/NeutronStars)
		 
add_executable (example-NeutronStars-ClausiusCSHRG NeutronStars-ClausiusCSHRG.cpp)
target_link_libraries (example-NeutronStars-ClausiusCSHRG ThermalFIST)
set_property(TARGET example-NeutronStars-ClausiusCSHRG PROPERTY FOLDER "examples/NeutronStars")
install (TARGETS example-NeutronStars-ClausiusCSHRG RUNTIME DESTINATION ${PROJECT_BINARY_DIR}/bin/examples/NeutronStars)

add_executable (example-NeutronStars-DDHRG-c0 NeutronStars-DDHRG-c0.cpp)
target_link_libraries (example-NeutronStars-DDHRG-c0 ThermalFIST)
set_property(TARGET example-NeutronStars-DDHRG-c0 PROPERTY FOLDER "examples/NeutronStars")
install (TARGETS example-NeutronStars-DDHRG-c0 RUNTIME DESTINATION ${PROJECT_BINARY_DIR}/bin/examples/NeutronStars)

add_executable (example-NeutronStars-DDHRG-c0-minimize NeutronStars-DDHRG-c0-minimize.cpp)
target_link_libraries (example-NeutronStars-DDHRG-c0-minimize ThermalFIST)
set_property(TARGET example-NeutronStars-DDHRG-c0-minimize PROPERTY FOLDER "examples/NeutronStars")
install (TARGETS example-NeutronStars-DDHRG-c0-minimize RUNTIME DESTINATION ${PROJECT_BINARY_DIR}/bin/examples/NeutronStars)

add_executable (example-NeutronStars-DDHRG-ClausiusTVM NeutronStars-DDHRG-ClausiusTVM.cpp)
target_link_libraries (example-NeutronStars-DDHRG-ClausiusTVM ThermalFIST)
set_property(TARGET example-NeutronStars-DDHRG-ClausiusTVM PROPERTY FOLDER "examples/NeutronStars")
install (TARGETS example-NeutronStars-DDHRG-ClausiusTVM RUNTIME DESTINATION ${PROJECT_BINARY_DIR}/bin/examples/NeutronStars)

add_executable (example-NeutronStars-ClausiusTVMHRG NeutronStars-ClausiusTVMHRG.cpp)
target_link_libraries (example-NeutronStars-ClausiusTVMHRG ThermalFIST)
set_property(TARGET example-NeutronStars-ClausiusTVMHRG PROPERTY FOLDER "examples/NeutronStars")
install (TARGETS example-NeutronStars-ClausiusTVMHRG RUNTIME DESTINATION ${PROJECT_BINARY_DIR}/bin/examples/NeutronStars)

add_executable (example-NeutronStars-DDHRG-ClausiusTVM-Str NeutronStars-DDHRG-ClausiusTVM-Str.cpp)
target_link_libraries (example-NeutronStars-DDHRG-ClausiusTVM-Str ThermalFIST)
set_property(TARGET example-NeutronStars-DDHRG-ClausiusTVM-Str PROPERTY FOLDER "examples/NeutronStars")
install (TARGETS example-NeutronStars-DDHRG-ClausiusTVM-Str RUNTIME DESTINATION ${PROJECT_BINARY_DIR}/bin/examples/NeutronStars)
