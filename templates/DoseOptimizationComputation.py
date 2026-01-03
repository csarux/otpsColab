# # Cálculo simple de dosis con optimizacion
# 
# ## Plan Prostata
# -----------------
# Modificado a partir del cuaderno de ejemplo SimpleDoseCalculationOptimization.ipynb de OpenTPS
# 
# En este cuaderno:
# - Se importan las imágenes CT y las estructuras de un paciente
# - Se crea un plan de un haz
# - Se calculan los beamlets
# - Se optmiza la dosis según las prescripciones y restricciones introducidas
# - Se calcula la dosis
# 
# Importación de módulos
import numpy as np
import os
from matplotlib import pyplot as plt

# Importación de los paquetes necesarios de opentps.core

from opentps.core.data.plan import ProtonPlanDesign
from opentps.core.data import DVH
from opentps.core.io import mcsquareIO
from opentps.core.io.scannerReader import readScanner
from opentps.core.processing.doseCalculation.doseCalculationConfig import DoseCalculationConfig
from opentps.core.processing.doseCalculation.protons.mcsquareDoseCalculator import MCsquareDoseCalculator
from opentps.core.io.dataLoader import readData
from opentps.core.data.plan import ObjectivesList
from opentps.core.data.plan import FidObjective
from opentps.core.io.serializedObjectIO import saveBeamlets, saveRTPlan, loadBeamlets, loadRTPlan
from opentps.core.processing.planOptimization.planOptimization import IntensityModulationOptimizer
from opentps.core.io.dicomIO import writeRTDose

# Leer la configuración del escáner CT y del modelo de haces

ctCalibration = readScanner(DoseCalculationConfig().scannerFolder)
bdl = mcsquareIO.readBDL(DoseCalculationConfig().bdlFile)

# ## Datos del paciente
# Leer las imágenes de CT y las estructuras.
#
# Los datos se importan a Drive mediante un enlace proporcionado en clase.
# 
# Son datos de un paciente real con un cáncer de próstata tratado en el Hospital de Fuenlabrada.
# 
# Los datos se han anonimazado al exportarlos del sistema de información oncológica ARIA

patientDataPath = "/content/PatientID/" 
patientData = readData(patientDataPath)
print(patientData)

# Escáner de simulación
ct = patientData[1]

# Estructuras de interés delimitadas
rt_struct= patientData[0]

#  Listar los nombres de los ROI y los volúmenes objetivo
rt_struct.print_ROINames()

# Definir el volumen objetivo
target = rt_struct.getContourByName('PTV prostata').getBinaryMask(origin=ct.origin,gridSize=ct.gridSize,spacing=ct.spacing)

# Definir los órganos de riesgo relevantes
OAR_rectum = rt_struct.getContourByName("Recto").getBinaryMask(origin=ct.origin,gridSize=ct.gridSize,spacing=ct.spacing)
OAR_bladder = rt_struct.getContourByName("Vejiga").getBinaryMask(origin=ct.origin,gridSize=ct.gridSize,spacing=ct.spacing)
BODY = rt_struct.getContourByName("BODY").getBinaryMask(origin=ct.origin,gridSize=ct.gridSize,spacing=ct.spacing)

# ## Configuración de MCSquare

mc2 = MCsquareDoseCalculator()
mc2.beamModel = bdl
mc2.nbPrimaries = 5e2
mc2.ctCalibration = ctCalibration

# Diseño del plan
# -----------
#
# Para mantener simple la plantilla de ejemplo diseñamos un plan con un único campo. 
# Hay mucho parámetros que afectan el tiempo de cálculo
# * targetMargin : A mayor margen mayor tiempo para hacer la dilación del objetivo
# * spotSpacing : A menor separación de los spots mayor número de spots 
# * layerSpacing : A menor separación entre capas mayor número de spots

beamNames = ["Beam1"]
gantryAngles = [90.]
couchAngles = [0.]

planInit = ProtonPlanDesign()
planInit.ct = ct
planInit.gantryAngles = gantryAngles
planInit.beamNames = beamNames
planInit.couchAngles = couchAngles
planInit.calibration = ctCalibration
planInit.spotSpacing = 6.0
planInit.layerSpacing = 6.0
planInit.targetMargin = 0.0
planInit.setScoringParameters(scoringSpacing=[2, 2, 2], adapt_gridSize_to_new_spacing=True)

# needs to be called after scoringGrid settings but prior to spot placement
planInit.defineTargetMaskAndPrescription(target = target, targetPrescription = 70.) 
        
plan = planInit.buildPlan()  # Determinar la localización de los spots
plan.PlanName = "ProstatePlan"

beamlets = mc2.computeBeamlets(ct, plan, roi=[target])
plan.planDesign.beamlets = beamlets
# doseImageRef = beamlets.toDoseImage()

# Objetivos
# ----------

plan.planDesign.objectives.addFidObjective(target, FidObjective.Metrics.DMAX, 70.5, 1.0)
plan.planDesign.objectives.addFidObjective(target, FidObjective.Metrics.DMIN, 70.5, 1.0)
# Other examples of objectives
plan.planDesign.objectives.addFidObjective(target, FidObjective.Metrics.DMEAN, 70, 1.0) 
# plan.planDesign.objectives.addFidObjective(roi, FidObjective.Metrics.DUNIFORM, 20, 1.0)
plan.planDesign.objectives.addFidObjective(target, FidObjective.Metrics.DVHMIN, 69, 1.0, volume = 95)
plan.planDesign.objectives.addFidObjective(target, FidObjective.Metrics.DVHMAX, 71, 1.0, volume = 5)
# plan.planDesign.objectives.addFidObjective(roi, FidObjective.Metrics.EUDMIN, 19.5, 1.0, EUDa = 0.2)
# plan.planDesign.objectives.addFidObjective(roi, FidObjective.Metrics.EUDMAX, 20, 1.0, EUDa = 1)
# plan.planDesign.objectives.addFidObjective(roi, FidObjective.Metrics.EUDUNIFORM, 20.5, 1.0, EUDa = 0.5)
plan.planDesign.objectives.addFidObjective(BODY, FidObjective.Metrics.DFALLOFF, weight=10, fallOffDistance=1, fallOffLowDoseLevel=0, fallOffHighDoseLevel=71)

# Optimizacicón del plan
# -------------

solver = IntensityModulationOptimizer(method='Scipy_L-BFGS-B', plan=plan, maxiter=50)
doseImage, ps = solver.optimize()

# Cálculo final de la dosis
# ----------------------

mc2.nbPrimaries = 1e6
doseImage = mc2.computeDose(ct, plan)

# Guardar la distribución de dosis calculada
writeRTDose(dose = doseImage, outputFolder = '/content/PatientID')

# DVH 
# --------------

target_DVH = DVH(target,doseImage)
rectum_DVH = DVH(OAR_rectum,doseImage)
bladder_DVH = DVH(OAR_bladder,doseImage)

# Mostrar algunos resultados
print('Resultados')
print ('------------')
print()
print(f'Cobertura del PTV D95: {target_DVH.D95} Gy y D5: {target_DVH.D5}')
