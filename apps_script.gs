/**
 * PickMe SKU Tagger - Google Sheets Integration
 * 
 * Instructions:
 * 1. Open your Google Sheet.
 * 2. Go to Extensions > Apps Script.
 * 3. Delete any code and paste this script.
 * 4. Update the CONFIG section below.
 * 5. Refresh the Sheet - a new menu "SKU Tagger" will appear.
 */

const CONFIG = {
  // Replace with your ngrok URL (e.g., "https://xyz.ngrok.io")
  BASE_URL: "http://localhost:8000", 
  
  // Replace with the API Key you set in src/server.py
  API_KEY: "bismillah",
  
  // Column Names in your active SKU tab
  COLS: {
    NAME: "Name",
    DESCRIPTION: "Description",
    CATEGORY: "Category",
    ORIG_GK: "Generic keywords",
    ORIG_BT: "basictype",
    // These will be dynamically determined based on domain
    REGION: "region",
    MARKET_CAT: "category"
  },
  
  // Sheet Names for Dictionaries
  DICTS: {
    GK: "GK",         // Generic Keywords tab
    BT: "BT",         // Basic Type tab
    REGION: "Region", // Region tab (for food)
    MARKET_CAT: "Category", // Category tab (for market)
    MAP: "BT_GK_Map"  // BT -> GK Mapping tab
  }
};

/**
 * Creates the custom menu.
 */
function onOpen() {
  const ui = SpreadsheetApp.getUi();
  ui.createMenu('SKU Tagger')
      .addItem('Run Tagging (Prompt Domain)', 'runTaggingWithPrompt')
      .addItem('Sync Dictionaries to Server', 'syncDictionariesPrompt')
      .addSeparator()
      .addItem('Setup Instructions', 'showInstructions')
      .addToUi();
}

function runTaggingWithPrompt() {
  const ui = SpreadsheetApp.getUi();
  const response = ui.alert('Select Domain', 'Is this for FOOD? (Yes = Food, No = Market)', ui.ButtonSet.YES_NO);
  const domain = (response == ui.Button.YES) ? "food" : "market";
  runTagging(domain);
}

function syncDictionariesPrompt() {
  const ui = SpreadsheetApp.getUi();
  const response = ui.alert('Select Domain to Sync', 'Sync dictionaries for FOOD? (Yes = Food, No = Market)', ui.ButtonSet.YES_NO);
  const domain = (response == ui.Button.YES) ? "food" : "market";
  syncDictionaries(domain);
}

/**
 * Main function to run the tagging.
 */
function runTagging(domain) {
  const ss = SpreadsheetApp.getActiveSpreadsheet();
  const currentSheet = ss.getActiveSheet();
  
  const thirdTagName = (domain === "food") ? CONFIG.COLS.REGION : CONFIG.COLS.MARKET_CAT;
  const suggestedThirdTagName = "Suggested " + thirdTagName.charAt(0).toUpperCase() + thirdTagName.slice(1);

  // 1. Setup Columns
  let headers = currentSheet.getRange(1, 1, 1, currentSheet.getLastColumn()).getValues()[0];
  
  const setupColumn = (origName, suggName) => {
    let suggIdx = headers.indexOf(suggName);
    if (suggIdx !== -1) return suggIdx; // Already exists
    
    let origIdx = headers.indexOf(origName);
    if (origIdx === -1) {
       // Try case-insensitive
       origIdx = headers.findIndex(h => h.toLowerCase() === origName.toLowerCase());
    }

    if (origIdx !== -1) {
      currentSheet.insertColumnAfter(origIdx + 1);
      currentSheet.getRange(1, origIdx + 2).setValue(suggName);
    } else {
      let lastCol = headers.length;
      currentSheet.getRange(1, lastCol + 1).setValue(suggName);
    }
    headers = currentSheet.getRange(1, 1, 1, currentSheet.getLastColumn()).getValues()[0];
    return headers.indexOf(suggName);
  };

  const gkOutIdx = setupColumn(CONFIG.COLS.ORIG_GK, "Suggested Generic Keywords");
  const btOutIdx = setupColumn(CONFIG.COLS.ORIG_BT, "Suggested Basic Type");
  const thirdTagOutIdx = setupColumn(thirdTagName, suggestedThirdTagName);

  // 2. Collect SKUs
  const data = currentSheet.getDataRange().getValues();
  const nameIdx = headers.indexOf(CONFIG.COLS.NAME);
  const descIdx = headers.indexOf(CONFIG.COLS.DESCRIPTION);
  const catIdx = headers.indexOf(CONFIG.COLS.CATEGORY);
  
  if (nameIdx === -1) {
    SpreadsheetApp.getUi().alert(`Could not find column "${CONFIG.COLS.NAME}" in the active sheet.`);
    return;
  }
  
  const skus = [];
  for (let i = 1; i < data.length; i++) {
    if (!data[i][nameIdx]) continue; // Skip empty rows
    skus.push({
      name: String(data[i][nameIdx] || ""),
      description: descIdx !== -1 ? String(data[i][descIdx] || "") : "",
      category: catIdx !== -1 ? String(data[i][catIdx] || "") : ""
    });
  }
  
  if (skus.length === 0) {
    SpreadsheetApp.getUi().alert("No SKU data found.");
    return;
  }

  // 3. Send to Local Server (without dictionaries to save bandwidth)
  const payload = {
    skus: skus,
    domain: domain,
    api_key: CONFIG.API_KEY
  };

  const ui = SpreadsheetApp.getUi();
  try {
    const options = {
      method: 'post',
      contentType: 'application/json',
      payload: JSON.stringify(payload),
      muteHttpExceptions: true
    };
    
    const response = UrlFetchApp.fetch(`${CONFIG.BASE_URL}/tag`, options);
    const result = JSON.parse(response.getContentText());
    
    if (response.getResponseCode() !== 200) {
      // If server says dictionaries are missing, offer to sync them
      if (result.detail && result.detail.includes("Dictionary") && result.detail.includes("missing")) {
        const syncResponse = ui.alert("Dictionaries Missing", "The server doesn't have the dictionaries for this domain. Sync them now?", ui.ButtonSet.YES_NO);
        if (syncResponse == ui.Button.YES) {
          syncDictionaries(domain);
          ui.alert("Dictionaries synced. Please run tagging again.");
          return;
        }
      }
      throw new Error(result.detail || "Server error");
    }

    // 4. Write Results
    writeResultsToSheet(currentSheet, result.results, domain, gkOutIdx, btOutIdx, thirdTagOutIdx);
    ui.alert(`Success! Processed ${skus.length} SKUs for ${domain}.`);
    
  } catch (e) {
    ui.alert(`Error: ${e.message}`);
  }
}

/**
 * Syncs dictionaries to the server to avoid sending them every time.
 */
function syncDictionaries(domain) {
  const ss = SpreadsheetApp.getActiveSpreadsheet();

  const dictGk = getSheetColumn(ss, CONFIG.DICTS.GK, 1);
  const dictBt = getSheetColumn(ss, CONFIG.DICTS.BT, 1);
  const thirdTagSheetName = (domain === "food") ? CONFIG.DICTS.REGION : CONFIG.DICTS.MARKET_CAT;
  const dictThirdTag = getSheetColumn(ss, thirdTagSheetName, 1);
  const btGkMap = getBtGkMap(ss, CONFIG.DICTS.MAP);

  const payload = {
    domain: domain,
    dict_gk: dictGk,
    dict_bt: dictBt,
    dict_third_tag: dictThirdTag,
    bt_gk_map: btGkMap,
    api_key: CONFIG.API_KEY
  };

  try {
    const options = {
      method: 'post',
      contentType: 'application/json',
      payload: JSON.stringify(payload),
      muteHttpExceptions: true
    };

    const response = UrlFetchApp.fetch(`${CONFIG.BASE_URL}/sync_dicts`, options);
    const result = JSON.parse(response.getContentText());

    if (response.getResponseCode() !== 200) {
      throw new Error(result.detail || "Sync failed");
    }
    return true;
  } catch (e) {
    SpreadsheetApp.getUi().alert(`Sync Error: ${e.message}`);
    return false;
  }
}

function getSheetColumn(ss, sheetName, colIndex) {
  const sheet = ss.getSheetByName(sheetName);
  if (!sheet) return [];
  const data = sheet.getDataRange().getValues();
  return data.map(row => String(row[colIndex-1] || "")).filter(v => v && v !== "null");
}

function getBtGkMap(ss, sheetName) {
  const sheet = ss.getSheetByName(sheetName);
  if (!sheet) return [];
  const data = sheet.getDataRange().getValues();
  if (data.length < 2) return [];

  const headers = data[0].map(h => h.toLowerCase().trim().replace(" ", ""));
  const btIdx = headers.indexOf("basictype");
  const gkIdx = headers.indexOf("generickeywords");
  
  if (btIdx === -1 || gkIdx === -1) return [];
  
  const results = [];
  for (let i = 1; i < data.length; i++) {
    if (data[i][btIdx] && data[i][gkIdx]) {
      results.push({
        "BasicType": String(data[i][btIdx]),
        "GenericKeywords": String(data[i][gkIdx])
      });
    }
  }
  return results;
}

function writeResultsToSheet(sheet, results, domain, gkIdx, btIdx, thirdTagIdx) {
  const thirdTagKey = (domain === "food") ? "suggested_region" : "suggested_category";
  const thirdTagStatusKey = (domain === "food") ? "region_status" : "category_status";

  const numRows = results.length;
  if (numRows === 0) return;

  // Prepare arrays for bulk update
  // We'll update the range that covers from the leftmost suggested column to the rightmost.
  const minIdx = Math.min(gkIdx, btIdx, thirdTagIdx);
  const maxIdx = Math.max(gkIdx, btIdx, thirdTagIdx);
  const numCols = maxIdx - minIdx + 1;

  const values = sheet.getRange(2, minIdx + 1, numRows, numCols).getValues();
  const backgrounds = sheet.getRange(2, minIdx + 1, numRows, numCols).getBackgrounds();

  for (let i = 0; i < numRows; i++) {
    const res = results[i];
    
    // Mapping to relative indices
    const relGkIdx = gkIdx - minIdx;
    const relBtIdx = btIdx - minIdx;
    const relTtIdx = thirdTagIdx - minIdx;

    values[i][relGkIdx] = res.suggested_gk;
    backgrounds[i][relGkIdx] = (res.gk_status === "LOW" || res.gk_status === "REVIEW") ? "#FFF2CC" : null;

    values[i][relBtIdx] = res.suggested_bt;
    backgrounds[i][relBtIdx] = (res.bt_status === "LOW" || res.bt_status === "REVIEW") ? "#FFF2CC" : null;

    values[i][relTtIdx] = res[thirdTagKey];
    backgrounds[i][relTtIdx] = (res[thirdTagStatusKey] === "LOW" || res[thirdTagStatusKey] === "REVIEW") ? "#FFF2CC" : null;
  }

  const range = sheet.getRange(2, minIdx + 1, numRows, numCols);
  range.setValues(values);
  range.setBackgrounds(backgrounds);
}

function showInstructions() {
  const html = `
    <div style="font-family: sans-serif; font-size: 14px;">
      <h3 style="color: #2c3e50;">PickMe SKU Tagger Setup</h3>
      <ol>
        <li>Start the server: <code>python src/server.py</code></li>
        <li>Expose with ngrok: <code>ngrok http 8000</code></li>
        <li>Update <b>BASE_URL</b> in the script with your ngrok URL.</li>
        <li>Run <b>Sync Dictionaries</b> once or whenever you update dictionary tabs.</li>
        <li>Use <b>Run Tagging</b> to tag your SKUs!</li>
      </ol>
      <p style="color: #7f8c8d;">Note: Ensure tabs <b>GK, BT, Region, Category, BT_GK_Map</b> exist.</p>
    </div>
  `;
  const output = HtmlService.createHtmlOutput(html).setWidth(450).setHeight(300);
  SpreadsheetApp.getUi().showModalDialog(output, "Setup Instructions");
}
