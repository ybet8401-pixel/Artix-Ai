package com.artix.studio

import android.content.Context
import androidx.room.Room
import androidx.test.core.app.ApplicationProvider
import androidx.test.ext.junit.runners.AndroidJUnit4
import com.artix.studio.ai.DeviceCapabilityInspector
import com.artix.studio.ai.ModelManifest
import com.artix.studio.data.db.ArtixDatabase
import com.artix.studio.data.db.ProjectRepository
import com.artix.studio.data.schema.DesignPreset
import com.artix.studio.engine.DocumentEngine
import com.artix.studio.render.DesignExporter
import com.artix.studio.render.ExportFormat
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

@RunWith(AndroidJUnit4::class)
class ArtixInstrumentedTest {

    @Test
    fun applicationInitializesAndInspectsDevice() {
        val context = ApplicationProvider.getApplicationContext<Context>()
        assertEquals("com.artix.studio", context.packageName.removeSuffix(".debug"))
        val caps = DeviceCapabilityInspector.inspect(context)
        assertTrue(caps.totalRamMb > 0L)
        assertEquals(3, ModelManifest.allModels.size)
    }

    @Test
    fun roomPersistenceAndPngJpgExportWorkOnDevice() = runBlocking {
        val context = ApplicationProvider.getApplicationContext<Context>()
        val db = Room.inMemoryDatabaseBuilder(context, ArtixDatabase::class.java)
            .allowMainThreadQueries()
            .build()
        try {
            val repo = ProjectRepository(db.projectDao())
            val doc = DocumentEngine.createNewDesign(
                title = "اختبار التصدير",
                prompt = "Minimalist obsidian and gold luxury poster",
                headlineText = "تَصْمِيمٌ إِبْدَاعِيٌّ",
                preset = DesignPreset.INSTAGRAM_POST,
                languageCode = "ar"
            )
            repo.saveDocument(doc)
            val loaded = repo.loadDocument(doc.id)
            assertNotNull(loaded)
            assertEquals(doc.layers.size, loaded?.layers?.size)

            val pngOut = File(context.cacheDir, "test_export.png")
            val jpgOut = File(context.cacheDir, "test_export.jpg")
            DesignExporter.exportToFile(doc, pngOut, ExportFormat.PNG).getOrThrow()
            DesignExporter.exportToFile(doc, jpgOut, ExportFormat.JPG).getOrThrow()
            assertTrue(pngOut.exists() && pngOut.length() > 1024L)
            assertTrue(jpgOut.exists() && jpgOut.length() > 1024L)
            pngOut.delete()
            jpgOut.delete()
        } finally {
            db.close()
        }
    }
}
