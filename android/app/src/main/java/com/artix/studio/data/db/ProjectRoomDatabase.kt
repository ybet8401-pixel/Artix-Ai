package com.artix.studio.data.db

import android.content.Context
import androidx.room.Dao
import androidx.room.Database
import androidx.room.Entity
import androidx.room.Insert
import androidx.room.OnConflictStrategy
import androidx.room.PrimaryKey
import androidx.room.Query
import androidx.room.Room
import androidx.room.RoomDatabase
import com.artix.studio.data.schema.DesignDocument
import kotlinx.coroutines.flow.Flow
import kotlinx.serialization.json.Json

@Entity(tableName = "design_projects")
data class DesignProjectEntity(
    @PrimaryKey val id: String,
    val title: String,
    val presetName: String,
    val width: Int,
    val height: Int,
    val documentJson: String,
    val thumbnailPath: String?,
    val updatedAtEpochMs: Long
)

@Dao
interface DesignProjectDao {
    @Query("SELECT * FROM design_projects ORDER BY updatedAtEpochMs DESC")
    fun observeAll(): Flow<List<DesignProjectEntity>>

    @Query("SELECT * FROM design_projects WHERE id = :id LIMIT 1")
    suspend fun getById(id: String): DesignProjectEntity?

    @Insert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun upsert(entity: DesignProjectEntity)

    @Query("DELETE FROM design_projects WHERE id = :id")
    suspend fun deleteById(id: String)
}

@Database(
    entities = [DesignProjectEntity::class],
    version = 1,
    exportSchema = true
)
abstract class ArtixDatabase : RoomDatabase() {
    abstract fun projectDao(): DesignProjectDao

    companion object {
        @Volatile
        private var INSTANCE: ArtixDatabase? = null

        fun getInstance(context: Context): ArtixDatabase {
            return INSTANCE ?: synchronized(this) {
                INSTANCE ?: Room.databaseBuilder(
                    context.applicationContext,
                    ArtixDatabase::class.java,
                    "artix_studio.db"
                ).build().also { INSTANCE = it }
            }
        }
    }
}

class ProjectRepository(
    private val dao: DesignProjectDao
) {
    private val json = Json { ignoreUnknownKeys = true; prettyPrint = false }

    val allProjects: Flow<List<DesignProjectEntity>> = dao.observeAll()

    suspend fun saveDocument(document: DesignDocument, thumbnailPath: String? = null) {
        val encoded = json.encodeToString(DesignDocument.serializer(), document)
        dao.upsert(
            DesignProjectEntity(
                id = document.id,
                title = document.title,
                presetName = document.preset.label,
                width = document.canvasWidth,
                height = document.canvasHeight,
                documentJson = encoded,
                thumbnailPath = thumbnailPath,
                updatedAtEpochMs = document.updatedAtEpochMs
            )
        )
    }

    suspend fun loadDocument(id: String): DesignDocument? {
        val row = dao.getById(id) ?: return null
        return runCatching {
            json.decodeFromString(DesignDocument.serializer(), row.documentJson)
        }.getOrNull()
    }

    suspend fun deleteProject(id: String) {
        dao.deleteById(id)
    }
}
