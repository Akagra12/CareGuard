import fs from "node:fs/promises";
import { SpreadsheetFile, Workbook } from "@oai/artifact-tool";

const outputDir = "C:/Users/AKAGRA/Desktop/Ai_in HEalth/project/ml_research/outputs";
await fs.mkdir(outputDir, { recursive: true });

const workbook = Workbook.create();
const patients = workbook.worksheets.add("Patient_Data");
const instructions = workbook.worksheets.add("Instructions");

patients.showGridLines = false;
patients.tabColor = "#1F4E78";
instructions.showGridLines = false;

const headers = [
  "patient_id", "heart_rate", "spo2", "temperature_c", "systolic_bp",
  "respiratory_rate", "wbc", "creatinine", "lactate", "age", "gender"
];
const rows = [
  ["P001", 108, 93, 38.5, 96, 24, 14.2, 1.8, 3.1, 68, 1],
  ["P002", 78, 98, 36.8, 122, 16, 7.2, 0.9, 1.1, 35, 0],
  ["P003", 120, 92, 39.2, 88, 28, 16.5, 2.1, 4.0, 74, 1],
  ["P004", 98, 96, 37.6, 110, 20, 11.8, 1.2, 1.8, 52, 0],
  ["P005", 130, 90, 39.0, 92, 26, 15.0, 1.6, 3.2, 63, 1],
  ["P006", 84, 97, 36.9, 128, 17, 6.9, 0.8, 1.0, 41, 0],
  ["P007", 116, 94, 38.2, 102, 23, 13.5, 1.4, 2.6, 70, 1],
  ["P008", 72, 99, 36.7, 118, 14, 5.8, 0.7, 0.9, 29, 0],
  ["P009", 105, 95, 37.9, 108, 21, 10.9, 1.1, 1.9, 57, 1],
  ["P010", 92, 97, 37.1, 124, 18, 8.1, 0.9, 1.2, 46, 0]
];

patients.getRange("A1:K11").values = [headers, ...rows];
const dataTable = patients.tables.add("A1:K11", true, "PatientInputTable");
dataTable.style = "TableStyleMedium2";
patients.getRange("A1:K1").format = {
  fill: "#1F4E78",
  font: { name: "Arial", size: 10, bold: true, color: "#FFFFFF" },
  horizontalAlignment: "center",
  verticalAlignment: "center",
  wrapText: true,
};
patients.getRange("A2:K11").format.font = { name: "Arial", size: 10, color: "#1F1F1F" };
patients.getRange("A1:K11").format.verticalAlignment = "center";
patients.getRange("B2:K11").format.numberFormat = "0.0";
patients.getRange("A2:A11").format.numberFormat = "@";
patients.getRange("J2:K11").format.numberFormat = "0";
patients.getRange("A1:K11").format.autofitColumns();
patients.getRange("A1:K11").format.autofitRows();
patients.getRange("A:A").format.columnWidth = 13;
patients.getRange("B:K").format.columnWidth = 15;
patients.freezePanes.freezeRows(1);

instructions.getRange("A1").values = [["Sample patient input data"]];
instructions.getRange("A1").format = { font: { name: "Arial", size: 14, bold: true, color: "#1F4E78" } };
instructions.getRange("A3:B14").values = [
  ["Purpose", "Ten synthetic sample rows for the Colab multiple-patient screening code."],
  ["Important", "Synthetic research data only. It is not real patient data and not a diagnosis."],
  ["patient_id", "Unique row identifier"],
  ["heart_rate", "beats/min"],
  ["spo2", "percent"],
  ["temperature_c", "degrees Celsius"],
  ["systolic_bp", "mmHg"],
  ["respiratory_rate", "breaths/min"],
  ["wbc", "K/uL"],
  ["creatinine", "mg/dL"],
  ["lactate", "mmol/L"],
  ["gender", "0 or 1, matching the training dataset encoding"]
];
instructions.getRange("A3:A14").format = { fill: "#D9EAF7", font: { name: "Arial", size: 10, bold: true, color: "#1F1F1F" } };
instructions.getRange("B3:B14").format = { font: { name: "Arial", size: 10, color: "#1F1F1F" }, wrapText: true };
instructions.getRange("A3:B14").format.borders = { preset: "all", style: "thin", color: "#D9D9D9" };
instructions.getRange("A:A").format.columnWidth = 22;
instructions.getRange("B:B").format.columnWidth = 65;
instructions.getRange("A1:B14").format.autofitRows();

workbook.recalculate();
const check = await workbook.inspect({ kind: "table", range: "Patient_Data!A1:K11", include: "values", tableMaxRows: 12, tableMaxCols: 11 });
console.log(check.ndjson);
const preview = await workbook.render({ sheetName: "Patient_Data", range: "A1:K11", scale: 1.5, format: "png" });
await fs.writeFile(`${outputDir}/sample_10_patient_input_preview.png`, new Uint8Array(await preview.arrayBuffer()));
const output = await SpreadsheetFile.exportXlsx(workbook);
await output.save(`${outputDir}/sample_10_patient_input.xlsx`);
